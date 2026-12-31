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
pub(super) const DATA_BITS: usize = terminal::CO_SPLIFF_DATA_BITS;
/// `|c W|_inf <= |c|_1 <= 2 * 64` for a lift with coefficients in `-2..=2`.
pub(super) const BETA: i64 = terminal::CO_SPLIFF_BETA;
/// Deeper sumchecks have more pad rings than `SHORT_NORM_SQ` carries with
/// the margin that `tests::rep3_short_norm_cap_holds_except_with_probability_2_128` checks.
pub(super) const MAX_ROUNDS: usize = 16;
const ATTEMPTS: usize = 256;

const _: () = {
    assert!(DIGIT_BITS as usize * LIMBS == 60 && DIGITS[1] == 1 << DIGIT_BITS);
    // The predicate adds the low byte and tests the rest.
    assert!(2 * BETA == 1 << LOW && DATA_BITS > LOW && DATA_BITS < 30);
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
    a.l.mul(a.r.add(b.r)).add(b.l.mul(a.r)).sub(a.o)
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
        if k == 0 {
            continue;
        }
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
/// `Predicate` computes the conjunction of this over all coordinates.
#[cfg(test)]
pub(super) fn inner(u: u64, v: i64, bits: usize) -> bool {
    let s = u as i64 + v + BETA;
    (2 * BETA..1 << bits).contains(&s)
}

const LOW: usize = 8;

/// One row per ring. The low byte of u plus v + 128 is in 0..=511.
/// If its carry is zero, only high = 0 fails. If it is one, only
/// high = all ones fails. Equivalently, every upper bit equals the
/// carry on failure. Compare the upper bits in parallel with the adder.
pub(super) struct Predicate {
    bits: usize,
    rings: usize,
    plan: trace::Plan,
    columns: [VecDeque<usize>; LOW + 1],
    all: trace::Plan,
    top: usize,
    work: Zeroizing<Three<trace::Circuit>>,
}

impl Predicate {
    pub fn new(rings: usize, bits: usize) -> Self {
        assert!(rings > 0 && (LOW + 1..=64).contains(&bits));
        let mut all = trace::Plan::new(2 + rings);
        let top = all.all(&(2..2 + rings).collect::<Vec<_>>());
        Self {
            bits,
            rings,
            plan: trace::Plan::new(2 + PM60_D * (1 + bits)),
            columns: array::from_fn(|_| VecDeque::with_capacity(PM60_D + 4)),
            all,
            top,
            work: Zeroizing::new(Default::default()),
        }
    }

    fn compile(&mut self, lift: &[i8; PM60_D]) -> usize {
        assert!(lift.iter().all(|c| c.unsigned_abs() <= 2));
        let (bits, plan, columns) = (self.bits, &mut self.plan, &mut self.columns);
        let wire = |m: usize| 2 + m;
        let mask = |i: usize, k: usize| 2 + PM60_D + i * bits + k;
        plan.reset(2 + PM60_D * (1 + bits));
        let negated: [usize; PM60_D] = array::from_fn(|i| plan.not(wire(i)));
        let mut ok = [0; PM60_D];
        for (i, dst) in ok.iter_mut().enumerate() {
            // Replace -w b with w (1-b) - w. The public bias covers
            // every negative coefficient, including negacyclic wraps.
            let mut constant = BETA;
            for (j, &w) in lift.iter().enumerate() {
                let (m, w) = if j <= i {
                    (i - j, w)
                } else {
                    (PM60_D + i - j, -w)
                };
                let node = match w {
                    0 => continue,
                    1.. => wire(m),
                    _ => {
                        constant += i64::from(w);
                        negated[m]
                    }
                };
                columns[w.unsigned_abs() as usize - 1].push_back(node);
            }
            for k in 0..LOW {
                let (lo, hi) = columns.split_at_mut(k + 1);
                let (column, carries) = (&mut lo[k], &mut hi[0]);
                if constant >> k & 1 != 0 {
                    column.push_back(trace::ONE);
                }
                column.push_back(mask(i, k));
                while column.len() > 3 {
                    let a = column.pop_front().unwrap();
                    let b = column.pop_front().unwrap();
                    let c = column.pop_front().unwrap();
                    let (s, carry) = plan.adder(a, b, c);
                    column.push_back(s);
                    carries.push_back(carry);
                }
                // The last sum of each column is an unused low bit.
                let a = column.pop_front().unwrap();
                if let Some(b) = column.pop_front() {
                    let c = column.pop_front().unwrap_or(trace::ZERO);
                    carries.push_back(plan.majority(a, b, c));
                }
            }
            // The byte sum is below 512, so at most one carry is set.
            let carry = columns[LOW]
                .drain(..)
                .fold(trace::ZERO, |a, b| plan.xor(a, b));
            let opposite = plan.not(mask(i, LOW));
            let mut high = [0; 64 - LOW - 1];
            let high = &mut high[..bits - LOW - 1];
            for (j, same) in high.iter_mut().enumerate() {
                *same = plan.xor(opposite, mask(i, LOW + 1 + j));
            }
            let equal = plan.all(high);
            let matches = plan.xor(opposite, carry);
            let fail = plan.and(equal, matches);
            *dst = plan.not(fail);
        }
        plan.all(&ok)
    }

    #[cfg(test)]
    pub fn and_gates(&self) -> usize {
        self.plan.and_gates()
    }

    pub fn load(&mut self, id: usize, wires: &Pair<Vec<u8>>, coords: usize, mask: &Pair<Vec<u8>>) {
        let pitch = self.rings.div_ceil(64);
        let len = (2 + PM60_D * (1 + self.bits)) * pitch;
        let nodes = &mut self.work[id].nodes;
        if nodes.len() < len {
            nodes.resize(len, [0; 2]);
        }
        nodes[..len].fill([0; 2]);
        for h in 0..2 {
            if (id + h).is_multiple_of(3) {
                for (k, node) in nodes[pitch..2 * pitch].iter_mut().enumerate() {
                    node[h] = u64::MAX >> (64 - (self.rings - 64 * k).min(64));
                }
            }
            trace::unpack_prefix(
                &wires[h],
                self.rings,
                PM60_D,
                coords,
                &mut nodes[2 * pitch..],
                h,
            );
            trace::unpack_rows(
                &mask[h],
                self.rings,
                PM60_D * self.bits,
                &mut nodes[(2 + PM60_D) * pitch..],
                h,
            );
        }
    }

    /// Combine the ring predicates in the same scratch and open one bit.
    pub fn check(
        &mut self,
        mut states: Three<&mut PartyState>,
        c: &[i8; PM60_D],
        channel: &mut ChannelStats,
    ) -> Result<bool> {
        let out = self.compile(c);
        let pitch = self.rings.div_ceil(64);
        trace::run(
            &self.plan,
            states.each_mut().map(|s| &mut **s),
            &mut self.work,
            self.rings,
            channel,
        )?;
        for p in self.work.iter_mut() {
            // The output plane lies beyond the input prefix overwritten here.
            assert!(out * pitch >= 2 + self.rings);
            let (inputs, result) = p.nodes.split_at_mut(out * pitch);
            for (r, dst) in inputs[2..2 + self.rings].iter_mut().enumerate() {
                *dst = result[r / 64].map(|v| v >> (r % 64) & 1);
            }
        }
        trace::run(&self.all, states, &mut self.work, 1, channel)?;
        #[cfg(test)]
        if tests::FAULT.get() == tests::Fault::Predicate {
            self.work[0].nodes[self.top][1] ^= 1;
        }
        let result = self.work.each_ref().map(|p| p.nodes[self.top]);
        for i in 0..3 {
            if result[i][1] != result[(i + 1) % 3][0] {
                return Err("REP3 cheating: inconsistent predicate replicas".into());
            }
        }
        let sent = channel.exchange(result.map(|v| [v[1] as u8 & 1]));
        let opened: Three<u8> =
            array::from_fn(|i| (result[i][0] ^ result[i][1]) as u8 & 1 ^ sent[i][0]);
        if opened[0] != opened[1] || opened[1] != opened[2] {
            return Err("REP3 cheating: predicate opening disagreement".into());
        }
        Ok(opened[0] == 1)
    }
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
    live: usize,
    // Reuse the same storage for every round and rejection attempt.
    y: Vec<Ring60>,
    y_short: Vec<i64>,
    packet: Vec<u8>,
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
        self.packet.zeroize();
        self.table.zeroize();
        for value in self
            .pads
            .iter_mut()
            .chain(self.endpoints.iter_mut().flatten())
        {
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
        let pair = Zeroizing::new(state.coins.each_mut().map(|rng| {
            let mut groups = Zeroizing::new([0; 8 * PM60_D / LIMBS]);
            PartyState::uniform(rng, &mut groups[..]);
            let mut limbs = [0; PM60_D];
            for (dst, v) in limbs
                .as_chunks_mut::<LIMBS>()
                .0
                .iter_mut()
                .zip(fields(&groups[..]))
            {
                *dst = digits(v);
            }
            limbs
        }));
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
            y_short: vec![0; short.len()],
            short,
            x: rings(&x),
            gaussian,
            pads,
            endpoints,
            table: vec![],
            prefix: Slot8::ZERO,
            live: 0,
            y: Vec::with_capacity(x.len() / PM60_D),
            packet: vec![0; 8 * (x.len() - RANK * PM60_D)],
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

    fn send(&mut self, words: &[u64]) -> &[u8] {
        let packet = &mut self.packet[..8 * words.len()];
        self.state.mask_into(packet, words.iter().copied());
        packet
    }

    fn commit(&mut self, vk: &VerifierKey) -> Result<&[u8]> {
        let image = vk
            .terminal_key_slots
            .map(&self.x, RANK)
            .ok_or("terminal width")?;
        Ok(self.send(image.as_flattened()))
    }

    fn prepare(&mut self, sys: &System, gamma: Slot8, n: usize) {
        let mut power = Slot8::ONE;
        self.live = sys.equations.len();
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

    // Only the equation prefix and the final pair containing the
    // dummy endpoints can contribute. Their positions are public.
    fn pairs(&self) -> impl Iterator<Item = usize> + use<> {
        let last = self.table.len() / 2 - 1;
        (0..self.live.div_ceil(2).min(last)).chain([last])
    }

    fn round(&mut self, i: usize) -> &[u8] {
        // Evaluate prefix/2 + (1-2t)u + t(t-1)v at t = 0, 1, 2.
        let half = self.prefix.scale(P60.div_ceil(2));
        let (u, v) = (self.pads[2 * i], self.pads[2 * i + 1]);
        let one = half.sub(u);
        let delta = v.sub(u);
        let mut evaluations = [half.add(u), one, one.add(delta).add(delta)];
        for j in self.pairs() {
            let (a, b) = (self.table[2 * j], self.table[2 * j + 1]);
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
        self.send(words.as_flattened())
    }

    fn bind(&mut self, i: usize, t: Slot8) {
        self.prefix = self.libra(i, t);
        let half = self.table.len() / 2;
        for j in self.pairs() {
            self.table[j] =
                array::from_fn(|h| self.table[2 * j][h].fold(self.table[2 * j + 1][h], t));
        }
        let live = self.live.div_ceil(2);
        if live < half - 1 {
            // Clear former equation rows in the gap before the folded dummy.
            for row in &mut self.table[live..self.live.min(half - 1)] {
                row.zeroize();
            }
        }
        self.live = live;
        for row in &mut self.table[half..] {
            row.zeroize();
        }
        self.table.truncate(half);
    }

    fn finish(&mut self) -> &[u8] {
        let a = self.table[0][0];
        self.send([a.l.0, a.r.0].as_flattened())
    }

    fn ties(&mut self, rows: &Rows) -> &[u8] {
        let images = tie_images(rows, &self.x);
        self.send(images.as_flattened())
    }

    /// Each mask coordinate is an additive share of the weighted sum
    /// of 26 shared bits. Assemble one ring at a time in coefficient order.
    fn mask(&mut self, d: &trace::DaBits, vk: &VerifierKey, rows: &Rows) -> Result<&[u8]> {
        let offset = u64::from(self.state.id == 0) << (DATA_BITS - 1);
        self.draw_short();
        self.y.clear();
        let mut coeff = Zeroizing::new([0i64; PM60_D]);
        for ring in d.field.chunks_exact(PM60_D * DATA_BITS * 8) {
            for (dst, limbs) in coeff.iter_mut().zip(ring.chunks_exact(DATA_BITS * 8)) {
                let v = fields(limbs)
                    .enumerate()
                    .fold(0, |v, (k, b)| add60(v, mul60(1 << k, b)));
                *dst = sub60(v, offset) as i64;
            }
            self.y.push(slots60(&coeff[..]));
        }
        assert_eq!(self.y.len() * PM60_D, self.data_len());
        self.y
            .extend(self.y_short.chunks_exact(PM60_D).map(slots60));
        let image = vk
            .terminal_key_slots
            .map(&self.y, RANK)
            .ok_or("terminal width")?;
        let ties = tie_images(rows, &self.y);
        let packet = &mut self.packet[..8 * PM60_D * (RANK + TIES)];
        self.state.mask_into(
            packet,
            image
                .as_flattened()
                .iter()
                .chain(ties.as_flattened())
                .copied(),
        );
        Ok(packet)
    }

    /// The rejection test on this party's own short vector, error block
    /// included: the others compute that part of the response from the
    /// exact images.
    fn local(&mut self, c: &[i8; PM60_D]) -> u8 {
        let t = exponent(c, &self.short, &self.y_short);
        u8::from(accepts(t, self.gaussian.neg_log_q100()))
    }

    fn respond(&mut self, c: &Ring60) -> &[u8] {
        let z = self.x[..self.x.len() - RANK]
            .iter()
            .zip(&self.y)
            .flat_map(|(x, y)| add_product(y, c, x));
        self.state.mask_into(&mut self.packet, z);
        &self.packet
    }
}

/// The public projection has a zero suffix on the free salt. Keep the
/// entire salt in the root, rejection test, norm bound and response.
fn tie_images(rows: &Rows, x: &[Ring60]) -> [Ring60; TIES] {
    rows.each_ref().map(|row| inner60(row, &x[..row.len()]))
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
            live: 0,
            packet: vec![],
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
    map_parties(parties.each_mut(), n >= 256, |p| p.prepare(sys, gamma, n));
    let mut claim = Slot8::ZERO;
    for i in 0..n.ilog2() as usize {
        let parallel = n >> i >= 256;
        let mut values = [[0; 8]; 3];
        open(
            channel,
            map_parties(parties.each_mut(), parallel, |p| p.round(i)),
            values.as_flattened_mut(),
        );
        let [zero, one, two] = values.map(Slot8);
        if zero.add(one) != claim {
            return Err("inconsistent shared row claim".into());
        }
        // The wire format omits the checked middle evaluation.
        proof.sumcheck_rounds.push((zero, two));
        let r = sumcheck::challenge(&mut tr, zero, two);
        claim = sumcheck::next(claim, zero, two, r);
        map_parties(parties.each_mut(), parallel, |p| p.bind(i, r));
    }
    let mut ab = [[0; 8]; 2];
    open(
        channel,
        parties.each_mut().map(Prover::finish),
        ab.as_flattened_mut(),
    );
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
    let (mut rows, rhs) = sumcheck::linear(sys, &mut tr, proof).ok_or("linear projection")?;
    let width = rows[0].len();
    // Inspect only verifier-derived coefficients, never either secret share.
    for row in &mut rows {
        let live = row
            .iter()
            .rposition(|v| *v != [0; PM60_D])
            .map_or(0, |i| i + 1);
        row.truncate(live);
    }
    open(
        &mut traffic.proof,
        parties.each_mut().map(|p| p.ties(&rows)),
        proof.linear_tie_rings.as_flattened_mut(),
    );
    terminal::check_constants(&proof.linear_tie_rings, rhs).ok_or("invalid shared witness")?;
    tr.absorb_rings(b"linear", &proof.linear_tie_rings);
    let anchor = tr.squeeze_digest(b"terminal");
    let roots: Vec<_> = proof.root_commitment.iter().map(expand_root).collect();
    let coords = parties[0].data[0].len();
    let start = parties[0].data_len();
    let mut d = trace::DaBits::new(start * DATA_BITS);
    let mut predicate = Predicate::new(start / PM60_D, DATA_BITS);
    let mut images = vec![[0; PM60_D]; RANK + TIES];
    let mut response = Zeroizing::new(vec![[0; PM60_D]; width]);
    let mut z = Zeroizing::new(Vec::with_capacity(width * PM60_D));
    let mut attempts = Attempts::default();
    for _ in 0..ATTEMPTS {
        attempts.masks += 1;
        trace::dabits(
            parties.each_mut().map(|p| &mut p.state),
            &mut d,
            &mut traffic.setup,
        )?;
        let [a, b, c] = map_parties(parties.each_mut(), true, |p| {
            p.mask(&d[p.state.id], vk, &rows)
        });
        open(&mut traffic.proof, [a?, b?, c?], images.as_flattened_mut());
        let (high, nonce_ties) = images.split_at_mut(RANK);
        for row in high.iter_mut() {
            transform_ring60(row, true);
            *row = row.map(|v| high_bits(v, K + 2));
        }
        let digest = terminal::nonce(&anchor, high, (&*nonce_ties).try_into()?);
        let lift = lift(&digest);
        // A function of public values. All parties retry together.
        if !terminal::profile_operator_bound(PROFILE, &lift) {
            continue;
        }
        attempts.local += 1;
        // In the ideal unclamped test each bit has probability 1/M.
        let bits = traffic
            .proof
            .broadcast(map_parties(parties.each_mut(), true, |p| [p.local(&lift)]));
        for (n, b) in attempts.accepts.iter_mut().zip(&bits) {
            *n += usize::from(b[0]);
        }
        if bits.iter().any(|b| b[0] == 0) {
            continue;
        }
        attempts.data += 1;
        let before = traffic.proof;
        for (id, p) in parties.iter().enumerate() {
            predicate.load(id, &p.wires, coords, &d[id].bits);
        }
        let accepted = predicate.check(
            parties.each_mut().map(|p| &mut p.state),
            &lift,
            &mut traffic.proof,
        )?;
        attempts.predicate.rounds += traffic.proof.rounds - before.rounds;
        attempts.predicate.bytes_per_party +=
            traffic.proof.bytes_per_party - before.bytes_per_party;
        if !accepted {
            continue;
        }
        #[cfg(test)]
        tests::RESPONSES.set(tests::RESPONSES.get() + 1);
        attempts.opened += 1;
        let c = slots60(&lift.map(i64::from));
        open(
            &mut traffic.proof,
            parties.each_mut().map(|p| p.respond(&c)),
            response.as_flattened_mut(),
        );
        let mut base = terminal::hint_base(vk, &response, &roots, &c).ok_or("response width")?;
        z.clear();
        for ring in response.iter_mut() {
            transform_ring60(ring, true);
            z.extend(ring.map(centered));
        }
        // Once a response has opened, a failed cut must never trigger
        // another attempt on the same witness.
        #[cfg(test)]
        if tests::FAULT.get() == tests::Fault::Outside {
            z[start - 1] = (1 << (DATA_BITS - 1)) - BETA;
        }
        if !terminal::co_spliff_in_box(&z[..start]) {
            return Err("REP3 cheating: opened data response outside the inner box".into());
        }
        let hint = pack_hint(&base, high, K + 2).ok_or("REP3 invalid opened response hint")?;
        let carry = use_hint(&mut base, &hint, K + 2).ok_or("invalid carries")?;
        let bound = (2 * ((width + RANK) * PM60_D) as u128) << (2 * K);
        if norm_sq(&z) + carry > bound || z.iter().any(|v| v.unsigned_abs() > 12u64 << K) {
            return Err("REP3 cheating: opened response failed norm or coefficient cut".into());
        }
        let response = rice_pack(&z, K).ok_or("REP3 invalid opened response encoding")?;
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
    let arithmetic = trace::convert(binary, sys.coords, &mut traffic)?;
    let [a, b, c] = arithmetic.map(|p| Prover::new(p, rounds));
    let mut parties = [a?, b?, c?];
    let [a, b, c] = map_parties(parties.each_mut(), true, |p| p.commit(vk));
    // Participants see the exact image. The receipt contains its rounding.
    // The conditional root bound credits one honest party's salt and errors.
    let mut images = vec![[0; PM60_D]; RANK];
    open(&mut traffic.proof, [a?, b?, c?], images.as_flattened_mut());
    let mut proof = SpliffProof {
        vk_digest: vk.vk_digest,
        statement_digest: *blake3::hash(statement).as_bytes(),
        profile: PROFILE,
        columns: 1,
        tables,
        root_commitment: images.into_iter().map(compress_root).collect(),
        sumcheck_rounds: Vec::with_capacity(rounds + 1),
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
