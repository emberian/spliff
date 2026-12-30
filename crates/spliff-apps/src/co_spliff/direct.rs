//! Three-party direct receipt under profile tag 5.
//!
//! The opened vector `x` has two kinds of coordinates.
//!
//! *Data.* The witness bits, replicated modulo `P60`. Their mask is
//! uniform on `[-2^(DATA_BITS-1), 2^(DATA_BITS-1))` and built from shared
//! random bits, so no party knows it. After the challenge the parties
//! evaluate under REP3 the predicate "every coordinate of `y + c W` lies in
//! the box shrunk by `BETA`" and open that one bit. Since `|c W| <= BETA`
//! in every coordinate, each response in the inner box has exactly one
//! mask, for every witness.
//!
//! *Short.* Tie masks, Libra pads, the dummy-row ring, free salt and the
//! error block. Each coordinate is a sum of per-party contributions, and
//! each contribution is known in the clear to one party (two for the
//! replicated dummy ring, whose owner masks it). A party masks its own
//! contribution `s_p` with a discrete Gaussian of width `2^LOG_SIGMA` and
//! runs Lyubashevsky rejection on its own vector. `|s_p|_2^2 <=
//! SHORT_NORM_SQ` and the public cut `OPERATOR` on the lift give
//! `sigma >= ALPHA |c s_p|_2`.
//!
//! The parties retry with fresh masks when the lift is over `OPERATOR`,
//! when a party rejects, or when the data bit is 0. The response is opened
//! only after all four accept.
//!
//! Statistical distance of the short part (the three local bits, and the
//! short response when it is opened) from the ideal rejection: below
//! `2^-90` per attempt, which is three parties at
//! `2^-96.6 + 2^-92 + 2^-108` each. The terms are the sampler (each draw
//! within `2^-110` of the discrete Gaussian, at most 10,496 draws a party
//! at `MAX_ROUNDS`), the fixed-point acceptance test (within `2^-92` of
//! the ideal one), and the clamp of the ideal test (probability below
//! `2^-108`). This is the number to quote for the response. The `2^-128`
//! of `SHORT_NORM_SQ` is the probability of the retry at setup: it bounds
//! the bias of the limb groups and is no bound on the response.
//!
//! A rejected attempt leaves the parties with the exact mask image `A y`,
//! the mask ties and the accept bits. In `lean/Spliff/CoSpliff.lean`,
//! `cospliff_rejected_attempt_and_root_lhl_hiding` bounds the cost of
//! replacing the image by uniform while retaining those disclosures.
//! It assumes the slot collision law, a key-independent experiment,
//! rejection probability at least `2^-128`, and one honest party with
//! 13 bits per salt coordinate and 30 per mask coordinate on the free
//! and error rings. Simulating the disclosures themselves and deriving
//! these hypotheses for the hash-dependent retry loop remain separate.
use super::*;
use spliff_core::{
    codec::{
        centered, compress_root, expand_root, high_bits, mod4_label, pack_hint, pack_lift,
        use_hint, DiscreteGaussian,
    },
    rice_pack,
    wire::{CO_SPLIFF_SIZE_LIMIT, TIES},
    SpliffProof, TableFoldSummary, TerminalProfile,
};
use spliff_verify::{
    hop::add_product,
    relation::{self, Equation, Form, System},
    sumcheck::{self, Rows, DIGITS, LIMBS, MASK_RINGS, PAD_START},
    terminal, VerifierKey,
};
use std::collections::VecDeque;

pub(super) const PROFILE: TerminalProfile = TerminalProfile::CoSpliffZk;
pub(super) const RANK: usize = PROFILE.rank();
pub(super) const K: u32 = PROFILE.rice(1);
/// Rings that enter the root and no published relation.
pub(super) const FREE_RINGS: usize = PROFILE.secret_rings();
/// A party's salt digit is uniform on `[-2^(SALT_BITS-1), 2^(SALT_BITS-1))`.
pub(super) const SALT_BITS: u32 = 13;
/// Tie-mask and pad digits: four centered radix-2^15 limbs per field element.
pub(super) const DIGIT_BITS: u32 = 15;
/// Width of one party's Gaussian mask on a short coordinate.
pub(super) const LOG_SIGMA: u32 = 29;
/// `sigma >= ALPHA |c s_p|_2`, and `ln M = 12 / ALPHA + 1 / (2 ALPHA^2)`.
pub(super) const ALPHA: u128 = 36;
/// Public cut on the operator norm of the lift, checked by the verifier too.
pub(super) const OPERATOR: i128 = terminal::CO_SPLIFF_OPERATOR;
/// Cap on a party's squared short norm.
pub(super) const SHORT_NORM_SQ: u128 = {
    let scale = ALPHA * OPERATOR as u128;
    (1 << (2 * LOG_SIGMA)) / (scale * scale)
};
/// `ln M` in Q100, rounded down.
pub(super) const LN_M: i128 = (((24 * ALPHA + 1) << 100) / (2 * ALPHA * ALPHA)) as i128;
/// The data mask has this many shared random bits per coordinate.
pub(super) const DATA_BITS: usize = 26;
/// `|c W|_inf <= |c|_1 <= 2 * 64` for a lift with coefficients in `-2..=2`.
pub(super) const BETA: i64 = 2 * PM60_D as i64;
/// Deeper sumchecks have more pad rings than `SHORT_NORM_SQ` carries with
/// the margin that `tests::rep3_short_norm_cap_holds_except_with_probability_2_128` checks.
pub(super) const MAX_ROUNDS: usize = 16;
const ATTEMPTS: usize = 256;

const _: () = {
    assert!(DIGIT_BITS as usize * LIMBS == 60 && DIGITS[1] == 1 << DIGIT_BITS);
    // The predicate adds nine low bits and tests the rest.
    assert!(BETA == 128 && DATA_BITS > 9 && DATA_BITS < 30);
    // Three Gaussians and the Rice parameter the verifier uses.
    assert!(LOG_SIGMA + 1 == K && 3 * (1u128 << (2 * LOG_SIGMA)) < 1 << (2 * K));
    // The Q100 exponent of the acceptance ratio is an exact shift.
    assert!(2 * LOG_SIGMA + 1 <= 100);
};

/// How often each stage of the response loop ran. Every stage after the
/// first is skipped once an earlier one rejects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Attempts {
    /// Fresh masks committed.
    pub masks: usize,
    /// Lifts under the operator cut, each followed by three local bits.
    pub local: usize,
    /// Local bits that were 1, by party, out of `local` each.
    pub accepts: [usize; 3],
    /// Data predicates evaluated and opened.
    pub data: usize,
    /// Responses opened. The last one is in the receipt.
    pub opened: usize,
    /// Traffic of the data predicates, included in `Traffic::proof`.
    pub predicate: ChannelStats,
}

pub struct Receipt {
    pub proof: Vec<u8>,
    pub traffic: Traffic,
    pub row_rounds: usize,
    pub attempts: Attempts,
}

#[derive(Default, Copy, Clone)]
struct Row {
    l: Slot8,
    r: Slot8,
    o: Slot8,
}

impl Zeroize for Row {
    fn zeroize(&mut self) {
        self.l.0.zeroize();
        self.r.0.zeroize();
        self.o.0.zeroize();
    }
}

impl Row {
    fn fold(self, b: Self, t: Slot8) -> Self {
        let f = |x: Slot8, y: Slot8| x.add(t.mul(y.sub(x)));
        Self {
            l: f(self.l, b.l),
            r: f(self.r, b.r),
            o: f(self.o, b.o),
        }
    }
}

fn contribution([a, b]: Pair<Row>) -> Slot8 {
    a.l.mul(a.r).add(a.l.mul(b.r)).add(b.l.mul(a.r)).sub(a.o)
}

fn pad(src: &[i64]) -> Slot8 {
    Slot8(array::from_fn(|j| {
        DIGITS
            .iter()
            .zip(&src[j * DIGITS.len()..])
            .fold(0, |v, (&d, &x)| add60(v, mul60(d, signed60(x.into()))))
    }))
}

/// Centered limbs of one field element. An exactly uniform element gives
/// a limb group whose weighted sum is exactly uniform modulo `P60`.
pub(super) fn digits(v: u64) -> [i64; LIMBS] {
    array::from_fn(|l| ((v >> (DIGIT_BITS as usize * l)) & 32767) as i64 - 16384)
}

/// Canonical field elements from the operating system, by rejection.
fn uniform_private(n: usize) -> Result<Vec<u64>> {
    let mut out = Vec::with_capacity(n);
    let mut buf = Zeroizing::new(vec![0; 8 * n]);
    while out.len() < n {
        entropy(&mut buf)?;
        out.extend(
            fields(&buf)
                .map(|w| w >> 4)
                .filter(|&v| v < P60)
                .take(n - out.len()),
        );
    }
    Ok(out)
}

pub(super) fn norm_sq(x: &[i64]) -> u128 {
    x.iter().map(|&v| i128::from(v).pow(2) as u128).sum()
}

/// `c * s` in `Z[X]/(X^64 + 1)`.
pub(super) fn negacyclic(c: &[i8; PM60_D], s: &[i64]) -> [i64; PM60_D] {
    let mut out = [0; PM60_D];
    for (j, &k) in c.iter().enumerate() {
        let k = i64::from(k);
        for i in 0..PM60_D - j {
            out[i + j] += k * s[i];
        }
        for i in PM60_D - j..PM60_D {
            out[i + j - PM60_D] -= k * s[i];
        }
    }
    out
}

/// The lift of the two-bit label with coefficients in `-2..=2`. The sign
/// of a residue 2 comes from the digest, so each coefficient has mean
/// zero. The verifier accepts any lift congruent to the label.
pub(super) fn lift(digest: &[u8; 32]) -> [i8; PM60_D] {
    let label = mod4_label(digest);
    let mut signs = [0; PM60_D / 8];
    blake3::Hasher::new_derive_key("spliff/rep3/lift-sign/v1")
        .update(digest)
        .finalize_xof()
        .fill(&mut signs);
    array::from_fn(|i| match label[i] {
        2 if (signs[i / 8] >> (i % 8)) & 1 == 1 => -2,
        3 => -1,
        v => v,
    })
}

/// One party's Lyubashevsky test for `z = y + v`, `v = c s`: accept with
/// probability `min(1, D_sigma(z) / (M D_(sigma,v)(z)))`. `t` is the exact
/// integer `2 <y, v> + |v|^2`, so the ratio is `exp(-t / 2^(2 LOG_SIGMA +
/// 1))`, and `neg_log` is `-ln U` in Q100 for 128 uniform bits `U`.
///
/// Residual: `neg_log` is within `2^-93` and `LN_M` within `2^-100`, so
/// the acceptance probability is within `2^-92` of the ideal one. The
/// minimum clamps only when `<z, v> < -12 sigma |v|`, which has
/// probability below `2^-108` once `sigma >= ALPHA |v|`.
pub(super) fn accepts(t: i128, neg_log: i128) -> bool {
    neg_log >= (t << (100 - 2 * LOG_SIGMA - 1)) + LN_M
}

/// `2 <y, c s> + |c s|^2` over the integers.
pub(super) fn exponent(c: &[i8; PM60_D], s: &[i64], y: &[i64]) -> i128 {
    let mut t = 0i128;
    for (s, y) in s.chunks_exact(PM60_D).zip(y.chunks_exact(PM60_D)) {
        for (v, &y) in negacyclic(c, s).into_iter().zip(y) {
            t += i128::from(v) * (2 * i128::from(y) + i128::from(v));
        }
    }
    t
}

/// Whether a mask `u = y + 2^(bits-1)` in `[0, 2^bits)` and a shift
/// `|v| <= BETA` give a response in the inner box. The shared circuit of
/// `predicate` computes the conjunction of this over all coordinates.
#[cfg(test)]
pub(super) fn inner(u: u64, v: i64, bits: usize) -> bool {
    let s = u as i64 + v + BETA;
    (2 * BETA..1 << bits).contains(&s)
}

/// A plan with one row per data ring. Nodes `2..66` are the wires of the
/// ring, then `bits` mask bits per coordinate, low bit first. The output
/// node is 1 when all 64 responses of the ring lie in the inner box.
///
/// Coefficient i of `c W` is a signed sum of wires with weights of
/// magnitude 1 and 2. A negative weight on `b` is the same weight on
/// `1 - b` minus a constant, so `s = u + v + BETA` is a sum of
/// nonnegative terms below `2^bits + 2 BETA`. Only its low nine bits need
/// an adder: with carry `c9` into the upper part `h` of `u`,
/// `s < 2 BETA` iff `h = 0`, `c9 = 0` and bit 8 is clear, and
/// `s >= 2^bits` iff `h` is all ones and `c9 = 1`.
pub(super) fn predicate(lift: &[i8; PM60_D], bits: usize) -> (trace::Plan, usize) {
    const LOW: usize = 9;
    assert!(bits > LOW && lift.iter().all(|c| c.unsigned_abs() <= 2));
    let wire = |m: usize| 2 + m;
    let mask = |i: usize, k: usize| 2 + PM60_D + i * bits + k;
    let mut plan = trace::Plan::new(2 + PM60_D * (1 + bits));
    let mut ok = Vec::with_capacity(PM60_D);
    let mut columns: [VecDeque<usize>; LOW + 2] = array::from_fn(|_| VecDeque::new());
    let mut high = Vec::with_capacity(bits - LOW);
    for i in 0..PM60_D {
        for column in &mut columns {
            column.clear();
        }
        let mut negative = 0;
        for (j, &w) in lift.iter().enumerate() {
            let (m, w) = if j <= i {
                (i - j, i64::from(w))
            } else {
                (PM60_D + i - j, -i64::from(w))
            };
            let node = match w {
                0 => continue,
                1.. => wire(m),
                _ => {
                    negative -= w;
                    plan.not(wire(m))
                }
            };
            columns[w.unsigned_abs() as usize - 1].push_back(node);
        }
        let constant = BETA - negative;
        assert!(constant >= 0);
        for (k, column) in columns.iter_mut().enumerate().take(LOW) {
            if (constant >> k) & 1 == 1 {
                column.push_back(trace::ONE);
            }
            column.push_back(mask(i, k));
        }
        // Carry-save reduction. The sum is below 2^(LOW + 1), so whatever
        // reaches the last column is zero.
        let mut sum = [trace::ZERO; LOW + 1];
        for k in 0..=LOW {
            while columns[k].len() > 1 {
                let (a, b) = (
                    columns[k].pop_front().unwrap(),
                    columns[k].pop_front().unwrap(),
                );
                let (s, carry) = match columns[k].pop_front() {
                    Some(c) => plan.adder(a, b, c),
                    None => (plan.xor(a, b), plan.and(a, b)),
                };
                columns[k].push_back(s);
                columns[k + 1].push_back(carry);
            }
            sum[k] = columns[k].pop_front().unwrap_or(trace::ZERO);
        }
        high.clear();
        high.extend((LOW..bits).map(|k| mask(i, k)));
        let ones = plan.all(&high);
        for n in &mut high {
            *n = plan.not(*n);
        }
        let zeros = plan.all(&high);
        let (n8, n9) = (plan.not(sum[LOW - 1]), plan.not(sum[LOW]));
        let under = plan.all(&[zeros, n9, n8]);
        let over = plan.and(ones, sum[LOW]);
        // The two failures exclude each other.
        let fail = plan.xor(under, over);
        ok.push(plan.not(fail));
    }
    let out = plan.all(&ok);
    (plan, out)
}

/// Party `id`'s two components of the predicate inputs.
pub(super) fn predicate_inputs(
    id: usize,
    wires: &Pair<Vec<u8>>,
    coords: usize,
    mask: &Pair<Vec<u8>>,
    rings: usize,
    bits: usize,
) -> Vec<trace::Plane> {
    let pitch = rings.div_ceil(64);
    let mut nodes = vec![[0; 2]; (2 + PM60_D * (1 + bits)) * pitch];
    for h in 0..2 {
        for r in 0..rings {
            let mut load =
                |i: usize, b: u8| nodes[i * pitch + r / 64][h] |= u64::from(b) << (r % 64);
            if (id + h).is_multiple_of(3) {
                load(trace::ONE, 1);
            }
            for j in 0..PM60_D {
                let i = r * PM60_D + j;
                if i < coords {
                    load(2 + j, trace::bit(&wires[h], i));
                }
            }
        }
        trace::unpack_rows(
            &mask[h],
            rings,
            PM60_D * bits,
            &mut nodes[(2 + PM60_D) * pitch..],
            h,
        );
    }
    nodes
}

/// Evaluate the predicate on every data ring, combine the rings, and open
/// the one resulting bit. Nothing else about the mask or the wires leaves
/// the sharing.
pub(super) fn data_accept(
    states: Three<&mut PartyState>,
    inputs: Three<Vec<trace::Plane>>,
    c: &[i8; PM60_D],
    rings: usize,
    bits: usize,
    channel: &mut ChannelStats,
) -> bool {
    let [s0, s1, s2] = states;
    let (plan, out) = predicate(c, bits);
    let pitch = rings.div_ceil(64);
    let nodes = Zeroizing::new(trace::run(
        &plan,
        [&mut *s0, &mut *s1, &mut *s2],
        inputs,
        rings,
        channel,
    ));
    let mut all = trace::Plan::new(2 + rings);
    let top = all.all(&(2..2 + rings).collect::<Vec<_>>());
    let inputs = array::from_fn(|id| {
        let mut v = vec![[0; 2]; 2 + rings];
        for h in 0..2 {
            v[trace::ONE][h] = u64::from((id + h).is_multiple_of(3));
            for r in 0..rings {
                v[2 + r][h] = (nodes[id][out * pitch + r / 64][h] >> (r % 64)) & 1;
            }
        }
        v
    });
    drop(nodes);
    let nodes = Zeroizing::new(trace::run(&all, [s0, s1, s2], inputs, 1, channel));
    // Party p receives the component it lacks from party p+1.
    let sent = channel.exchange(nodes.each_ref().map(|n| vec![(n[top][1] & 1) as u8]));
    let opened: Three<u8> =
        array::from_fn(|p| (nodes[p][top][0] ^ nodes[p][top][1]) as u8 & 1 ^ sent[p][0]);
    assert!(opened[0] == opened[1] && opened[1] == opened[2]);
    opened[0] == 1
}

pub(super) struct Prover {
    state: PartyState,
    data: Pair<Vec<i64>>,
    wires: Pair<Vec<u8>>,
    /// This party's contribution on the bank and error coordinates.
    short: Vec<i64>,
    x: Vec<Ring60>,
    gaussian: DiscreteGaussian,
    pads: Vec<Slot8>,
    endpoints: Pair<Pair<Slot8>>,
    table: Vec<Pair<Row>>,
    prefix: Slot8,
    // One attempt.
    y: Vec<Ring60>,
    y_short: Vec<i64>,
    mask: Pair<Vec<u8>>,
}

/// A party's contribution on the bank and error coordinates: exactly
/// uniform limb groups for the tie masks and pads, the given dummy-ring
/// component, then uniform salt. The constant coefficient of every mask
/// ring stays zero: it carries the checked constant of the tie.
pub(super) fn short_contribution(rounds: usize, dummy: &[i64]) -> Result<Vec<i64>> {
    let bank = sumcheck::bank_width(PROFILE, rounds, false);
    let mut s = vec![0; (bank + RANK) * PM60_D];
    let ties = MASK_RINGS * PM60_D / LIMBS;
    let groups = Zeroizing::new(uniform_private(ties + rounds * PM60_D / LIMBS)?);
    for (g, &v) in groups[..ties].iter().enumerate() {
        let (tie, k) = (g / PM60_D, g % PM60_D);
        if k != 0 {
            for (l, d) in digits(v).into_iter().enumerate() {
                s[(tie * LIMBS + l) * PM60_D + k] = d;
            }
        }
    }
    let end = PAD_START + rounds * PM60_D;
    for (dst, &v) in s[PAD_START..end]
        .as_chunks_mut::<LIMBS>()
        .0
        .iter_mut()
        .zip(&groups[ties..])
    {
        *dst = digits(v);
    }
    s[end..end + PM60_D].copy_from_slice(dummy);
    let salt = &mut s[end + PM60_D..];
    let mut bytes = Zeroizing::new(vec![0; 2 * salt.len()]);
    entropy(&mut bytes)?;
    for (dst, b) in salt.iter_mut().zip(bytes.as_chunks::<2>().0) {
        *dst = i64::from(u16::from_le_bytes(*b) & ((1 << SALT_BITS) - 1)) - (1 << (SALT_BITS - 1));
    }
    Ok(s)
}

impl Drop for Prover {
    fn drop(&mut self) {
        self.data.zeroize();
        self.wires.zeroize();
        self.short.zeroize();
        self.x.zeroize();
        self.y.zeroize();
        self.y_short.zeroize();
        self.mask.zeroize();
        self.table.zeroize();
        for value in self.pads.iter_mut().chain(self.endpoints.iter_mut().flatten()) {
            value.0.zeroize();
        }
        self.prefix.0.zeroize();
    }
}

impl Prover {
    fn new(input: trace::Arithmetic, rounds: usize) -> Result<Self> {
        let trace::Arithmetic {
            mut state,
            x: data,
            bits: wires,
        } = input;
        let bank = sumcheck::bank_width(PROFILE, rounds, false);
        if bank != MASK_RINGS + rounds + 1 + FREE_RINGS {
            return Err("co-SPLIFF bank layout".into());
        }
        // Only the dummy row ring needs replication for the local cross
        // products. Component p comes from edge stream p.
        let groups = Zeroizing::new(state.uniform(PM60_D / LIMBS));
        let pair = Zeroizing::new(
            groups
                .each_ref()
                .map(|v| fields(v).flat_map(digits).collect::<Vec<_>>()),
        );
        // A witness-independent retry of probability below 2^-128 (see
        // MAX_ROUNDS), so the limb groups stay uniform up to that distance.
        let short = loop {
            let mut s = short_contribution(rounds, &pair[0])?;
            if norm_sq(&s) <= SHORT_NORM_SQ {
                break s;
            }
            s.zeroize();
        };
        let dummy = PAD_START + rounds * PM60_D;
        let pads = short[PAD_START..dummy]
            .chunks_exact(PM60_D / 2)
            .map(pad)
            .collect();
        let endpoints = pair.each_ref().map(|v| [pad(v), pad(&v[PM60_D / 2..])]);
        let padded = data[0].len().next_multiple_of(PM60_D);
        let mut x = Zeroizing::new(Vec::with_capacity(padded + short.len()));
        x.extend_from_slice(&data[0]);
        x.resize(padded, 0);
        x.extend_from_slice(&short);
        let mut seed = Zeroizing::new([0; 32]);
        entropy(&mut seed[..])?;
        let gaussian = Self::gaussian(&seed)?;
        Ok(Self {
            state,
            data,
            wires,
            short,
            x: rings(&x),
            gaussian,
            pads,
            endpoints,
            table: vec![],
            prefix: Slot8::ZERO,
            y: vec![],
            y_short: vec![],
            mask: Default::default(),
        })
    }

    /// The stream of a party's short masks and of its rejection coins.
    fn gaussian(seed: &[u8; 32]) -> Result<DiscreteGaussian> {
        DiscreteGaussian::new(LOG_SIGMA, blake3::Hasher::new_keyed(seed).finalize_xof())
            .ok_or_else(|| "Gaussian width".into())
    }

    fn data_len(&self) -> usize {
        self.x.len() * PM60_D - self.short.len()
    }

    /// A fresh mask on this party's short coordinates.
    fn draw_short(&mut self) -> &[i64] {
        self.y_short.resize(self.short.len(), 0);
        self.gaussian.fill_fixed(&mut self.y_short);
        &self.y_short
    }

    fn commit(&mut self, vk: &VerifierKey) -> Result<Vec<u8>> {
        let image = vk
            .terminal_key_slots
            .map(&self.x, RANK)
            .ok_or("terminal width")?;
        Ok(self.state.masked(image.as_flattened().iter().copied()))
    }

    fn prepare(&mut self, sys: &System, gamma: Slot8, n: usize) {
        let mut power = Slot8::ONE;
        self.table = vec![[Row::default(); 2]; n];
        for (dst, Equation(l, r, o)) in self.table.iter_mut().zip(&sys.equations) {
            for (h, v) in dst.iter_mut().enumerate() {
                // Constants belong to component zero exactly once.
                let eval = |f: &Form| {
                    let a = f.eval(&self.data[h]);
                    if (self.state.id + h).is_multiple_of(3) {
                        a
                    } else {
                        sub60(a, f.constant)
                    }
                };
                *v = Row {
                    l: power.scale(eval(l)),
                    r: Slot8::from_scalar(eval(r)),
                    o: power.scale(eval(o)),
                };
            }
            power = power.mul(gamma);
        }
        for h in 0..2 {
            self.table[n - 2][h].l = self.endpoints[h][0];
            self.table[n - 1][h].r = self.endpoints[h][1];
        }
    }

    fn libra(&self, i: usize, t: Slot8) -> Slot8 {
        let [a, b] = sumcheck::basis(t);
        self.prefix
            .scale(P60.div_ceil(2))
            .add(a.mul(self.pads[2 * i]))
            .add(b.mul(self.pads[2 * i + 1]))
    }

    fn round(&mut self, i: usize) -> Vec<u8> {
        let mut evaluations = [0, 1, 2].map(|t| self.libra(i, Slot8::from_scalar(t)));
        for pair in self.table.chunks_exact(2) {
            let [a, b] = [pair[0], pair[1]];
            let two = array::from_fn(|h| {
                let extrapolate = |x: Slot8, y: Slot8| y.add(y).sub(x);
                Row {
                    l: extrapolate(a[h].l, b[h].l),
                    r: extrapolate(a[h].r, b[h].r),
                    o: extrapolate(a[h].o, b[h].o),
                }
            });
            for (v, term) in evaluations.iter_mut().zip([a, b, two]) {
                *v = v.add(contribution(term));
            }
        }
        let words = evaluations.map(|s| s.0);
        self.state.masked(words.as_flattened().iter().copied())
    }

    fn bind(&mut self, i: usize, t: Slot8) {
        self.prefix = self.libra(i, t);
        let half = self.table.len() / 2;
        for j in 0..half {
            self.table[j] =
                array::from_fn(|h| self.table[2 * j][h].fold(self.table[2 * j + 1][h], t));
        }
        for row in &mut self.table[half..] {
            row.zeroize();
        }
        self.table.truncate(half);
    }

    fn finish(&mut self) -> Vec<u8> {
        let a = self.table[0][0];
        self.state
            .masked([a.l.0, a.r.0].as_flattened().iter().copied())
    }

    fn ties(&mut self, rows: &Rows) -> Vec<u8> {
        let images = rows
            .each_ref()
            .map(|row| inner60(row, &self.x[..row.len()]));
        self.state.masked(images.as_flattened().iter().copied())
    }

    /// Fresh masks for one attempt, then the mask image and its ties.
    fn mask(&mut self, d: trace::DaBits, vk: &VerifierKey, rows: &Rows) -> Result<Vec<u8>> {
        let offset = if self.state.id == 0 {
            1 << (DATA_BITS - 1)
        } else {
            0
        };
        // This party's additive component of the shared uniform mask.
        let mut y = Zeroizing::new(Vec::with_capacity(self.x.len() * PM60_D));
        y.extend(d.field[0]
            .chunks_exact(DATA_BITS)
            .map(|limbs| {
                let v = limbs
                    .iter()
                    .enumerate()
                    .fold(0, |v, (k, &b)| add60(v, mul60(1 << k, b)));
                sub60(v, offset) as i64
            }));
        assert_eq!(y.len(), self.data_len());
        y.extend_from_slice(self.draw_short());
        self.y.clear();
        self.y.extend(y.chunks_exact(PM60_D).map(slots60));
        self.mask.zeroize();
        self.mask = d.bits;
        let image = vk
            .terminal_key_slots
            .map(&self.y, RANK)
            .ok_or("terminal width")?;
        let ties = rows
            .each_ref()
            .map(|row| inner60(row, &self.y[..row.len()]));
        Ok(self.state.masked(
            image
                .as_flattened()
                .iter()
                .chain(ties.as_flattened())
                .copied()
                .collect::<Vec<_>>()
                .into_iter(),
        ))
    }

    /// The rejection test on this party's own short vector, error block
    /// included: the others compute that part of the response from the
    /// exact images.
    fn local(&mut self, c: &[i8; PM60_D]) -> u8 {
        let t = exponent(c, &self.short, &self.y_short);
        u8::from(accepts(t, self.gaussian.neg_log_q100()))
    }

    fn respond(&mut self, c: &Ring60) -> Vec<u8> {
        let z: Vec<_> = self
            .x
            .iter()
            .zip(&self.y)
            .take(self.x.len() - RANK)
            .map(|(x, y)| add_product(y, c, x))
            .collect();
        self.state.masked(z.as_flattened().iter().copied())
    }
}

#[cfg(test)]
impl Prover {
    /// A party that holds `short` and nothing else, for driving
    /// `draw_short` and `local` as `opening` does.
    pub(super) fn short_only(short: Vec<i64>, seed: &[u8; 32]) -> Result<Self> {
        Ok(Self {
            state: PartyState {
                id: 0,
                coins: [seed; 2].map(|k| blake3::Hasher::new_keyed(k).finalize_xof()),
            },
            data: Default::default(),
            wires: Default::default(),
            short,
            x: vec![],
            gaussian: Self::gaussian(seed)?,
            pads: vec![],
            endpoints: [[Slot8::ZERO; 2]; 2],
            table: vec![],
            prefix: Slot8::ZERO,
            y: vec![],
            y_short: vec![],
            mask: Default::default(),
        })
    }

    /// One attempt on the short coordinates: the fresh mask and the bit
    /// the party would broadcast.
    pub(super) fn short_attempt(&mut self, c: &[i8; PM60_D]) -> (&[i64], bool) {
        self.draw_short();
        let bit = self.local(c);
        (&self.y_short, bit == 1)
    }
}

fn rings(v: &[i64]) -> Vec<Ring60> {
    v.chunks_exact(PM60_D).map(slots60).collect()
}

fn sumcheck_rounds(
    parties: &mut Three<Prover>,
    sys: &System,
    proof: &mut SpliffProof,
    channel: &mut ChannelStats,
    n: usize,
) -> Result<()> {
    let mut tr = terminal::begin(proof);
    let gamma = tr.draw_slot8(b"rows");
    for p in &mut *parties {
        p.prepare(sys, gamma, n);
    }
    let mut claim = Slot8::ZERO;
    for i in 0..n.ilog2() as usize {
        let values = open(channel, parties.each_mut().map(|p| p.round(i)));
        let [zero, one, two] = array::from_fn(|j| Slot8(values.as_chunks::<8>().0[j]));
        if zero.add(one) != claim {
            return Err("inconsistent shared row claim".into());
        }
        // The wire format omits the checked middle evaluation.
        proof.sumcheck_rounds.push((zero, two));
        let r = sumcheck::challenge(&mut tr, zero, two);
        claim = sumcheck::next(claim, zero, two, r);
        for p in &mut *parties {
            p.bind(i, r);
        }
    }
    let final_values = open(channel, parties.each_mut().map(Prover::finish));
    let ab = final_values.as_chunks::<8>().0;
    proof.sumcheck_rounds.push((Slot8(ab[0]), Slot8(ab[1])));
    Ok(())
}

fn opening(
    vk: &VerifierKey,
    parties: &mut Three<Prover>,
    sys: &System,
    proof: &mut SpliffProof,
    traffic: &mut Traffic,
) -> Result<Attempts> {
    let mut tr = terminal::begin(proof);
    let (rows, rhs) = sumcheck::linear(sys, &mut tr, proof).ok_or("linear projection")?;
    let ties = open(
        &mut traffic.proof,
        parties.each_mut().map(|p| p.ties(&rows)),
    );
    proof.linear_tie_rings = ties.as_chunks::<PM60_D>().0.try_into()?;
    terminal::check_constants(&proof.linear_tie_rings, rhs).ok_or("invalid shared witness")?;
    tr.absorb_rings(b"linear", &proof.linear_tie_rings);
    let anchor = tr.squeeze_digest(b"terminal");
    let roots: Vec<_> = proof.root_commitment.iter().map(expand_root).collect();
    let coords = parties[0].data[0].len();
    let start = parties[0].data_len();
    let mut attempts = Attempts::default();
    for _ in 0..ATTEMPTS {
        attempts.masks += 1;
        let d = trace::dabits(
            parties.each_mut().map(|p| &mut p.state),
            start * DATA_BITS,
            &mut traffic.setup,
        );
        let mut d = d.into_iter();
        let [a, b, c] = parties
            .each_mut()
            .map(|p| p.mask(d.next().unwrap(), vk, &rows));
        let images = open(&mut traffic.proof, [a?, b?, c?]);
        let (w, nonce_ties) = images.as_chunks::<PM60_D>().0.split_at(RANK);
        let high: Vec<_> = w
            .iter()
            .copied()
            .map(|mut row| {
                transform_ring60(&mut row, true);
                row.map(|v| high_bits(v, K + 2))
            })
            .collect();
        let digest = terminal::nonce(&anchor, &high, nonce_ties.try_into()?);
        let lift = lift(&digest);
        // A function of public values. All parties retry together.
        if !terminal::profile_operator_bound(PROFILE, &lift) {
            continue;
        }
        attempts.local += 1;
        // Each bit is a coin of bias 1/M whatever the party holds, so the
        // three bits are sent as they are.
        let bits = traffic
            .proof
            .broadcast(parties.each_mut().map(|p| vec![p.local(&lift)]));
        for (n, b) in attempts.accepts.iter_mut().zip(&bits) {
            *n += usize::from(b[0]);
        }
        if bits.iter().any(|b| b[0] == 0) {
            continue;
        }
        attempts.data += 1;
        let before = traffic.proof;
        let inputs = array::from_fn(|id| {
            let p = &parties[id];
            predicate_inputs(id, &p.wires, coords, &p.mask, start / PM60_D, DATA_BITS)
        });
        let accepted = data_accept(
            parties.each_mut().map(|p| &mut p.state),
            inputs,
            &lift,
            start / PM60_D,
            DATA_BITS,
            &mut traffic.proof,
        );
        attempts.predicate.rounds += traffic.proof.rounds - before.rounds;
        attempts.predicate.bytes_per_party +=
            traffic.proof.bytes_per_party - before.bytes_per_party;
        if !accepted {
            continue;
        }
        attempts.opened += 1;
        let c = slots60(&lift.map(i64::from));
        let mut z = open(
            &mut traffic.proof,
            parties.each_mut().map(|p| p.respond(&c)),
        );
        let v = z.as_chunks_mut::<PM60_D>().0;
        let mut base = terminal::hint_base(vk, v, &roots, &c).ok_or("response width")?;
        for ring in v {
            transform_ring60(ring, true);
        }
        let z: Vec<_> = z.into_iter().map(centered).collect();
        // Tail events of an opened, witness-independent response.
        let Some(hint) = pack_hint(&base, &high, K + 2) else {
            continue;
        };
        let carry = use_hint(&mut base, &hint, K + 2).ok_or("invalid carries")?;
        let bound = (2 * ((rows[0].len() + RANK) * PM60_D) as u128) << (2 * K);
        if norm_sq(&z) + carry > bound || z.iter().any(|v| v.unsigned_abs() > 12u64 << K) {
            continue;
        }
        let Some(response) = rice_pack(&z, K) else {
            continue;
        };
        let mut bytes = pack_lift(PROFILE, &lift).ok_or("challenge lift")?;
        bytes.extend(hint);
        bytes.extend(response);
        proof.schnorr_digest = digest;
        proof.rice_response = bytes;
        return Ok(attempts);
    }
    Err("co-SPLIFF response attempts exhausted".into())
}

/// Standalone unlinked one-column proof. No input stream, reconstructed
/// assignment or single-prover entry point is available to these parties.
pub fn prove_rep3(vk: &VerifierKey, statement: &[u8], hints: Three<HintShare>) -> Result<Receipt> {
    let [t] = vk.srel.tables.as_slice() else {
        return Err("expected one table".into());
    };
    if spliff_verify::links::required(&vk.srel) {
        return Err("linked tables need a link transcript".into());
    }
    let tables = vec![TableFoldSummary {
        table_idx: 0,
        active_rows: hints[0].rows as u64,
        num_panels: 1,
        pack_rows: 1,
        stage1_digest: [0; 32],
    }];
    let (sys, _) = relation::compile_packed(&vk.srel, &tables, statement)
        .ok_or("invalid or oversized direct relation")?;
    let n = (sys.equations.len() + 2).next_power_of_two();
    let rounds = n.ilog2() as usize;
    if rounds > MAX_ROUNDS {
        return Err("relation too deep for the co-SPLIFF short-norm cap".into());
    }
    let width = sys.coords.div_ceil(PM60_D) + sumcheck::bank_width(PROFILE, rounds, false);
    if width > vk.terminal_key_slots.len() / PM60_RANK {
        return Err("relation too wide for the terminal key".into());
    }
    let mut traffic = Traffic::default();
    let binary = trace::evaluate(t, statement, hints, &mut traffic)?;
    let arithmetic = trace::convert(binary, sys.coords, &mut traffic);
    let [a, b, c] = arithmetic.map(|p| Prover::new(p, rounds));
    let mut parties = [a?, b?, c?];
    let [a, b, c] = parties.each_mut().map(|p| p.commit(vk));
    // The participants see the exact image T = A x, the receipt only its
    // rounding. The free salt and error block of the other two parties
    // enter T and no published relation, and their budget
    // (`tests::rep3_statistical_budget_for_root_and_mask_images`) makes T
    // statistically uniform given everything else, so T needs no mask.
    let images = open(&mut traffic.proof, [a?, b?, c?]);
    let mut proof = SpliffProof {
        vk_digest: vk.vk_digest,
        statement_digest: *blake3::hash(statement).as_bytes(),
        profile: PROFILE,
        columns: 1,
        tables,
        root_commitment: images
            .as_chunks::<PM60_D>()
            .0
            .iter()
            .copied()
            .map(compress_root)
            .collect(),
        sumcheck_rounds: vec![],
        cascade_commitments: vec![],
        linear_tie_rings: [[0; PM60_D]; TIES],
        schnorr_digest: [0; 32],
        rice_response: vec![],
    };
    sumcheck_rounds(&mut parties, &sys, &mut proof, &mut traffic.proof, n)?;
    let attempts = opening(vk, &mut parties, &sys, &mut proof, &mut traffic)?;
    let proof = proof.to_bytes();
    if proof.len() >= CO_SPLIFF_SIZE_LIMIT || !vk.verify_co_spliff(statement, &proof) {
        return Err("verifier rejected co-SPLIFF receipt".into());
    }
    Ok(Receipt {
        proof,
        traffic,
        row_rounds: rounds,
        attempts,
    })
}
