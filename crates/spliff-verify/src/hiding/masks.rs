//! Pads stored as digits of a committed vector, and the sumcheck rounds
//! sent under them by the folded protocol.
//!
//! Every vector of the folded format holds short digits. A value that
//! hides a field element must be uniform over the field, so one digit
//! cannot be a pad: a multilinear evaluation weights it by a coefficient
//! the verifier does not choose and it covers 12 or 15 of 240 bits. A pad
//! here is `4` limbs of `digits` balanced digits each, read back with the
//! weights `basis_l * 2^(bits * d)`. That reading is exact wherever the
//! verifier chooses the weights of a linear form on the vector: in the
//! linear batch of a layer and in the rows of the terminal opening. The
//! limbs are drawn uniformly below `P60`, so the pad is uniform in `E4`.
//!
//! Where a pad can be read decides where it may be stored. A layer
//! transports only one multilinear evaluation of the vector it folds, but
//! the next vector holds every level of that vector's commitment tree above
//! the bottom one verbatim. Pads committed in the top level of the tree
//! (one key block, bound by the root check alone) are therefore fixed
//! before the sumcheck over the vector starts and readable under chosen
//! weights one layer later. The same rings hold [`PadCodec::blind_rings`]
//! rings of blinding digits. The codec controls the digit distribution
//! and the entropy budget, without checking the commitment key.
//!
//! A sumcheck of a public claim over `n` variables then runs as follows.
//! Round `i` has pads `a_i, b_i` and sends
//! `s_i(X) + shift_i + a_i (1 - 2X) + b_i X (X - 1)` at 0 and 2, where
//! `shift_(i+1) = (shift_i + a_i (1 - 2 r_i) + b_i r_i (r_i - 1)) / 2`. The
//! added polynomial has Boolean sum `2 shift_i`, which is what the earlier
//! rounds added to the running claim, so the verifier's recursion is the
//! clear one. Both sent values are uniform given all earlier messages. The
//! summand at the point is never sent: [`mask_terms`] gives it as the
//! last running claim minus a public combination of the pads, and the
//! check `L(r) W(r) = that` is one linear equation on the next vector.
use super::Aff;
use crate::pcs::eq_bits_e4 as eq_index;
use alloc::{vec, vec::Vec};
use spliff_core::{
    field::{add60, mul60, signed60, P60, PM60_D, PM60_SLOTS},
    E4,
};
use zeroize::{Zeroize, Zeroizing};

/// How pads and blinding digits are laid out in rings of balanced digits
/// in `[-2^(bits-1), 2^(bits-1))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadCodec {
    pub bits: u32,
    pub digits: usize,
}

const E4_BASIS: [E4; 4] = [
    E4([1, 0, 0, 0]),
    E4([0, 1, 0, 0]),
    E4([0, 0, 1, 0]),
    E4([0, 0, 0, 1]),
];

impl PadCodec {
    /// Four 15-bit digits per limb.
    pub const WIDE: Self = Self { bits: 15, digits: 4 };
    /// Five 12-bit digits per limb, the range of the layer lookup.
    pub const TABLE: Self = Self { bits: 12, digits: 5 };

    /// Coefficients of a ring that hold one pad.
    pub const fn coords(&self) -> usize {
        4 * self.digits
    }

    pub const fn per_ring(&self) -> usize {
        PM60_D / self.coords()
    }

    pub const fn rings(&self, pads: usize) -> usize {
        pads.div_ceil(self.per_ring())
    }

    /// Size a bank of blinding digits independently of the pad packing.
    /// For each nonempty CRT support, cover its image plus 256 bits and
    /// 8 bits for the union over 255 supports. Both image and digit bits
    /// scale with the number of slots, so one slot sets the maximum.
    pub(crate) const fn blind_rings_for_bits(rank: usize, bits: u32) -> usize {
        let degree = PM60_D / PM60_SLOTS;
        (rank * degree * 60 + 264).div_ceil(degree * bits as usize)
    }

    /// Blinding rings with the same digit width as the pads.
    pub const fn blind_rings(&self, rank: usize) -> usize {
        Self::blind_rings_for_bits(rank, self.bits)
    }

    const fn half(&self) -> i64 {
        1 << (self.bits - 1)
    }

    /// The weight of limb `l`, digit `d` of a pad.
    pub fn weight(&self, l: usize, d: usize) -> E4 {
        E4_BASIS[l].scale(1 << (self.bits as usize * d))
    }

    /// The value of the pad stored in `coords`.
    pub fn value(&self, coords: &[i32]) -> E4 {
        debug_assert_eq!(coords.len(), self.coords());
        E4(core::array::from_fn(|l| {
            (0..self.digits).fold(0, |v, d| {
                let digit = signed60(i128::from(coords[self.digits * l + d]));
                add60(v, mul60(1 << (self.bits as usize * d), digit))
            })
        }))
    }

    /// All pads of `rings`, in order.
    pub fn values(&self, rings: &[[i32; PM60_D]]) -> Vec<E4> {
        rings
            .iter()
            .flat_map(|ring| {
                ring[..self.per_ring() * self.coords()]
                    .chunks_exact(self.coords())
                    .map(|c| self.value(c))
            })
            .collect()
    }

    /// Fill whole rings with uniform digits. `fill` supplies entropy.
    pub fn blind(
        &self,
        rings: &mut [[i32; PM60_D]],
        fill: &mut dyn FnMut(&mut [u8]) -> Option<()>,
    ) -> Option<()> {
        if !(1..=16).contains(&self.bits) {
            return None;
        }
        let mut bytes = Zeroizing::new([0u8; 2 * PM60_D]);
        for ring in rings.iter_mut() {
            if fill(&mut bytes[..]).is_none() {
                rings.as_flattened_mut().zeroize();
                return None;
            }
            for (dst, pair) in ring.iter_mut().zip(bytes.chunks_exact(2)) {
                let word = i64::from(u16::from_le_bytes([pair[0], pair[1]]));
                *dst = ((word & ((1 << self.bits) - 1)) - self.half()) as i32;
            }
        }
        Some(())
    }

    /// Fill whole rings with fresh pads: each limb is the balanced digit
    /// string of a uniform residue below `P60`, so [`Self::value`] of every
    /// pad is uniform in `E4`. Coefficients beyond the last pad of a ring
    /// are zero.
    pub fn draw(
        &self,
        rings: &mut [[i32; PM60_D]],
        fill: &mut dyn FnMut(&mut [u8]) -> Option<()>,
    ) -> Option<()> {
        if !(1..=16).contains(&self.bits) || !(1..=PM60_D / 4).contains(&self.digits)
            || self.digits != 60usize.div_ceil(self.bits as usize)
        {
            return None;
        }
        let mask = (1i64 << self.bits) - 1;
        let mut word = Zeroizing::new([0u8; 8]);
        for ring in rings.iter_mut() {
            *ring = [0; PM60_D];
            for limb in ring[..self.per_ring() * self.coords()].chunks_exact_mut(self.digits) {
                let v = loop {
                    if fill(&mut word[..]).is_none() {
                        rings.as_flattened_mut().zeroize();
                        return None;
                    }
                    let v = u64::from_le_bytes(*word) & ((1 << 60) - 1);
                    if v < P60 {
                        break v as i64;
                    }
                };
                for (d, dst) in limb.iter_mut().enumerate() {
                    *dst = (((v >> (self.bits as usize * d)) & mask) - self.half()) as i32;
                }
            }
        }
        Some(())
    }

    /// Evaluate at `(eq_coeff, r_ring)` the multilinear weights that read
    /// `sum_k kappa_k pad_k` from pad rings starting at ring `base`. Pad
    /// `k` is in ring `k / per_ring`. Terms are grouped by ring.
    pub fn weights_eval(
        &self,
        terms: &[(u32, E4)],
        base: usize,
        eq_coeff: &[E4; PM60_D],
        r_ring: &[E4],
    ) -> E4 {
        let per_ring = self.per_ring();
        let slots: Vec<E4> = (0..per_ring)
            .map(|slot| {
                let mut acc = E4::ZERO;
                for l in 0..4 {
                    for d in 0..self.digits {
                        let at = eq_coeff[self.coords() * slot + self.digits * l + d];
                        acc = acc.add(self.weight(l, d).mul(at));
                    }
                }
                acc
            })
            .collect();
        let mut total = E4::ZERO;
        let mut ring = usize::MAX;
        let mut at = E4::ZERO;
        for &(k, kappa) in terms {
            let k = k as usize;
            if k / per_ring != ring {
                ring = k / per_ring;
                at = eq_index(r_ring, base + ring);
            }
            total = total.add(kappa.mul(at).mul(slots[k % per_ring]));
        }
        total
    }

    /// The same weights by ring, for a party that holds the vector.
    pub fn weight_rings(&self, terms: &[(u32, E4)], rings: usize) -> Vec<[E4; PM60_D]> {
        let mut out = vec![[E4::ZERO; PM60_D]; rings];
        for &(k, kappa) in terms {
            let k = k as usize;
            let row = &mut out[k / self.per_ring()];
            for l in 0..4 {
                for d in 0..self.digits {
                    let c = self.coords() * (k % self.per_ring()) + self.digits * l + d;
                    row[c] = row[c].add(kappa.mul(self.weight(l, d)));
                }
            }
        }
        out
    }
}

/// Pads of a masked degree-two sumcheck of a public claim.
pub const fn sumcheck_pads(vars: usize) -> usize {
    2 * vars
}

/// The summand at the point `r` of a masked sumcheck whose last running
/// claim is `public`, in the pads `first..first + 2 * r.len()`:
/// `public - sum_j 2^(j - n + 1) (a_j (1 - 2 r_j) + b_j r_j (r_j - 1))`.
pub fn mask_terms(r: &[E4], public: E4, first: u32) -> Aff {
    let mut terms = vec![(0, E4::ZERO); 2 * r.len()];
    let mut weight = E4::ONE;
    for (j, &x) in r.iter().enumerate().rev() {
        let at = u32::try_from(2 * j).ok().and_then(|i| first.checked_add(i))
            .filter(|&i| i < u32::MAX).expect("pad index overflow");
        terms[2 * j] = (at, E4::ZERO.sub(weight.mul(linear(x))));
        terms[2 * j + 1] = (at + 1, E4::ZERO.sub(weight.mul(quadratic(x))));
        weight = weight.scale(P60.div_ceil(2));
    }
    Aff { c: public, terms }
}

fn linear(x: E4) -> E4 {
    E4::ONE.sub(x.add(x))
}

fn quadratic(x: E4) -> E4 {
    x.mul(x.sub(E4::ONE))
}

/// The prover's side of the same sumcheck. It keeps its own true claim.
#[derive(Clone, Copy, Debug, Default)]
pub struct Masker {
    shift: E4,
}

impl Masker {
    /// What to send for a round whose polynomial is `zero` and `two` at 0
    /// and 2, under the pads `a, b` of that round.
    pub fn send(&self, zero: E4, two: E4, a: E4, b: E4) -> [E4; 2] {
        [
            zero.add(self.shift).add(a),
            two.add(self.shift).sub(a.scale(3)).add(b.add(b)),
        ]
    }

    /// Record the challenge of the round just sent.
    pub fn bind(&mut self, x: E4, a: E4, b: E4) {
        let mask = a.mul(linear(x)).add(b.mul(quadratic(x)));
        self.shift = self.shift.add(mask).scale(P60.div_ceil(2));
    }
}

/// A sumcheck whose summand carries the public factor
/// `eq(p, X) = (1 - p)(1 - X) + p X` in every variable and whose rounds are
/// sent as the quadratic cofactor at 0 and 2, as the range lookup sends
/// them. The claim may itself be hidden.
///
/// The verifier holds the claim as `public - shift`, with `shift` affine in
/// pads. The pads `a, b` of a round add `a (X - p) + b X (X - 1)` to the
/// cofactor. That leaves `(1 - p) q(0) + p q(1)` unchanged, so the cofactor
/// at 1 follows from `public` as in the clear protocol, and the claim after
/// the round is `public' - shift'` with
/// `shift' = shift + a (x - p) + b x (x - 1)`. Both sent values are uniform
/// given the earlier ones when `p != 0`. No message carries the claim and
/// no equation is left over: the last claim is an affine form like the first.
#[derive(Clone, Debug)]
pub struct Cofactor {
    pub public: E4,
    pub shift: Aff,
}

impl Cofactor {
    pub fn new(claim: &Aff) -> Self {
        Self {
            public: claim.c,
            shift: Aff {
                c: E4::ZERO,
                terms: claim.terms.iter().map(|&(i, k)| (i, E4::ZERO.sub(k))).collect(),
            },
        }
    }

    /// Consume the pair sent for a variable with equality point `p`, whose
    /// inverse is `p_inv`, and the challenge `x` drawn after it. `a` and `b`
    /// are the indices of the round's pads.
    pub fn round(&mut self, p: E4, p_inv: E4, zero: E4, two: E4, x: E4, a: u32, b: u32) {
        let one = self.public.sub(E4::ONE.sub(p).mul(zero)).mul(p_inv);
        self.public = crate::pcs::e4_sc_next(zero.add(one), zero, two, x);
        self.shift.terms.push((a, x.sub(p)));
        self.shift.terms.push((b, quadratic(x)));
    }

    /// The hidden claim.
    pub fn claim(&self) -> Aff {
        Aff::public(self.public).sub(&self.shift)
    }
}

/// The prover's side of [`Cofactor`]. `shift` starts as the prover's value
/// of the public part of the claim minus the claim.
#[derive(Clone, Copy, Debug, Default)]
pub struct CofactorMasker {
    pub shift: E4,
}

impl CofactorMasker {
    pub fn send(&self, p: E4, zero: E4, two: E4, a: E4, b: E4) -> [E4; 2] {
        [
            zero.add(self.shift).sub(a.mul(p)),
            two.add(self.shift)
                .add(a.mul(E4::from_scalar(2).sub(p)))
                .add(b.add(b)),
        ]
    }

    pub fn bind(&mut self, p: E4, x: E4, a: E4, b: E4) {
        self.shift = self.shift.add(a.mul(x.sub(p))).add(b.mul(quadratic(x)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::Transcript;

    fn coins(seed: u8) -> impl FnMut(&mut [u8]) -> Option<()> {
        let mut xof = blake3::Hasher::new_keyed(&[seed; 32]).finalize_xof();
        move |buf| {
            xof.fill(buf);
            Some(())
        }
    }

    #[test]
    fn entropy_failure_clears_partial_output() {
        for codec in [PadCodec::TABLE, PadCodec::WIDE] {
            let mut data = [[1; PM60_D]; 3];
            let mut remaining = 17;
            assert!(codec.draw(&mut data, &mut |bytes| {
                remaining -= 1;
                bytes.fill(1);
                (remaining > 0).then_some(())
            }).is_none());
            assert_eq!(data, [[0; PM60_D]; 3]);
            data.fill([1; PM60_D]);
            let mut remaining = 2;
            assert!(codec.blind(&mut data, &mut |bytes| {
                remaining -= 1;
                bytes.fill(1);
                (remaining > 0).then_some(())
            }).is_none());
            assert_eq!(data, [[0; PM60_D]; 3]);
        }
    }

    #[test]
    fn blinding_is_minimal_over_all_nonempty_crt_supports() {
        use crate::pcs::PCS_RANK;

        // These are entropy budgets. The byte sampler supports up to 16 bits.
        for (bits, want) in [(1, 753), (2, 377), (12, 63), (15, 51), (18, 42)] {
            let rings = PadCodec::blind_rings_for_bits(PCS_RANK, bits);
            assert_eq!(rings, want);
            for support in 1..=u8::MAX {
                let coords = 8 * support.count_ones() as usize;
                assert!(rings * coords * bits as usize >= coords * PCS_RANK * 60 + 264);
            }
            assert!((rings - 1) * 8 * (bits as usize) < 8 * PCS_RANK * 60 + 264);
        }
        for (codec, want) in [(PadCodec::WIDE, 51), (PadCodec::TABLE, 63)] {
            assert_eq!(codec.blind_rings(PCS_RANK), want);
            assert_eq!(codec.per_ring() * codec.coords() + PM60_D % codec.coords(), PM60_D);
        }
        assert_eq!((PadCodec::WIDE.per_ring(), PadCodec::TABLE.per_ring()), (4, 3));
    }

    #[test]
    fn folded_tree_uses_the_profile_blinding_budget() {
        use crate::pcs::layers::blind_rings;
        use spliff_core::TerminalProfile::*;

        for profile in [CompactZk, ZeroAbortZk] {
            assert_eq!(blind_rings(profile), 64);
        }
        for profile in [StatisticalLhlZk, StatisticalLhlZk72] {
            assert_eq!(blind_rings(profile), 377);
        }
    }

    #[test]
    fn drawn_digits_are_in_range_and_recombine_under_the_weights() {
        for codec in [PadCodec::WIDE, PadCodec::TABLE] {
            let half = 1 << (codec.bits - 1);
            let mut data = vec![[0i32; PM60_D]; 5];
            codec.draw(&mut data[..3], &mut coins(3)).unwrap();
            codec.blind(&mut data[3..], &mut coins(4)).unwrap();
            assert!(data.iter().flatten().all(|&d| (-half..half).contains(&d)));
            // Both extremes occur among 128 blinding digits of at most 15 bits
            // only by luck. The sign does.
            assert!(data[3..].iter().flatten().any(|&d| d < 0));
            assert!(data[3..].iter().flatten().any(|&d| d > 0));
            let used = codec.per_ring() * codec.coords();
            assert!(data[..3].iter().all(|ring| ring[used..].iter().all(|&d| d == 0)));

            let pads = codec.values(&data[..3]);
            assert_eq!(pads.len(), 3 * codec.per_ring());
            let mut tr = Transcript::new(&[11; 32], &[codec.bits as u8; 32]);
            let terms: Vec<(u32, E4)> = (0..pads.len() as u32)
                .filter(|k| k % 5 != 1)
                .map(|k| (k, tr.draw_e4(b"kappa")))
                .collect();
            let want = terms
                .iter()
                .fold(E4::ZERO, |v, &(k, c)| v.add(c.mul(pads[k as usize])));
            let weights = codec.weight_rings(&terms, 3);
            let direct = weights.iter().zip(&data).fold(E4::ZERO, |v, (w, ring)| {
                w.iter()
                    .zip(ring)
                    .fold(v, |v, (&w, &x)| v.add(w.scale(signed60(i128::from(x)))))
            });
            assert_eq!(direct, want);

            // The multilinear extension of those weights, with the pad
            // rings at an offset inside a larger vector.
            let base = 40;
            let r_c: [E4; 6] = core::array::from_fn(|_| tr.draw_e4(b"c"));
            let r_r: Vec<E4> = (0..7).map(|_| tr.draw_e4(b"r")).collect();
            let eq = |r: &[E4]| -> Vec<E4> {
                (0..1usize << r.len()).map(|i| eq_index(r, i)).collect()
            };
            let eq_c: [E4; PM60_D] = eq(&r_c).try_into().unwrap();
            let eq_r = eq(&r_r);
            let mut extension = E4::ZERO;
            for (i, row) in weights.iter().enumerate() {
                for (c, &w) in row.iter().enumerate() {
                    extension = extension.add(w.mul(eq_r[base + i]).mul(eq_c[c]));
                }
            }
            assert_eq!(codec.weights_eval(&terms, base, &eq_c, &r_r), extension);
        }
    }

    /// A limb takes every residue once: the digit strings of `0..P60` are
    /// distinct and their weighted sum is the residue shifted by a constant.
    #[test]
    fn a_limb_is_a_shift_of_its_residue() {
        for codec in [PadCodec::WIDE, PadCodec::TABLE] {
            let shift = (0..codec.digits).fold(0, |v, d| {
                add60(v, mul60(1 << (codec.bits as usize * d), 1 << (codec.bits - 1)))
            });
            for v in [0u64, 1, 4095, 4096, 32767, 32768, (1 << 59) + 12345, P60 - 1] {
                let mut coords = vec![0i32; codec.coords()];
                for d in 0..codec.digits {
                    let digit = (v >> (codec.bits as usize * d)) & ((1 << codec.bits) - 1);
                    coords[d] = digit as i32 - (1 << (codec.bits - 1));
                }
                assert_eq!(add60(codec.value(&coords).0[0], shift), v);
            }
        }
    }

    fn fold(v: &mut Vec<E4>, x: E4) {
        *v = v
            .chunks_exact(2)
            .map(|p| p[0].add(x.mul(p[1].sub(p[0]))))
            .collect();
    }

    /// Values of `sum_b l(b) w(b)` restricted to the first variable at 0 and 2.
    fn grid(l: &[E4], w: &[E4]) -> [E4; 2] {
        let mut out = [E4::ZERO; 2];
        for (a, b) in l.chunks_exact(2).zip(w.chunks_exact(2)) {
            out[0] = out[0].add(a[0].mul(b[0]));
            let at = |p: &[E4]| p[1].add(p[1]).sub(p[0]);
            out[1] = out[1].add(at(a).mul(at(b)));
        }
        out
    }

    fn next(claim: E4, zero: E4, two: E4, x: E4) -> E4 {
        let one = claim.sub(zero);
        let second = two.sub(one).sub(one).add(zero).scale(P60.div_ceil(2));
        zero.add(x.mul(one.sub(zero).add(x.sub(E4::ONE).mul(second))))
    }

    /// The sent messages, and the true rounds with the point and the
    /// value `l(r) w(r)`.
    fn prove(
        mut l: Vec<E4>,
        mut w: Vec<E4>,
        pads: &[E4],
        challenges: &[E4],
    ) -> (Vec<[E4; 2]>, Vec<[E4; 2]>, E4) {
        let mut masker = Masker::default();
        let (mut wire, mut clear) = (Vec::new(), Vec::new());
        for (i, &x) in challenges.iter().enumerate() {
            let [zero, two] = grid(&l, &w);
            clear.push([zero, two]);
            wire.push(masker.send(zero, two, pads[2 * i], pads[2 * i + 1]));
            masker.bind(x, pads[2 * i], pads[2 * i + 1]);
            fold(&mut l, x);
            fold(&mut w, x);
        }
        (wire, clear, l[0].mul(w[0]))
    }

    fn verify(claim: E4, wire: &[[E4; 2]], challenges: &[E4]) -> Aff {
        let public = wire
            .iter()
            .zip(challenges)
            .fold(claim, |c, (m, &x)| next(c, m[0], m[1], x));
        mask_terms(challenges, public, 0)
    }

    #[test]
    fn masked_rounds_bind_every_message_and_carry_nothing_of_the_summand() {
        let mut tr = Transcript::new(&[21; 32], &[22; 32]);
        for n in 1..=6usize {
            let draw = |tr: &mut Transcript, k: usize| -> Vec<E4> {
                (0..k).map(|_| tr.draw_e4(b"v")).collect()
            };
            let l = draw(&mut tr, 1 << n);
            let w = draw(&mut tr, 1 << n);
            let claim = l.iter().zip(&w).fold(E4::ZERO, |s, (a, b)| s.add(a.mul(*b)));
            let challenges = draw(&mut tr, n);
            let pads = draw(&mut tr, sumcheck_pads(n));

            let (wire, clear, end) = prove(l.clone(), w.clone(), &pads, &challenges);
            let value = verify(claim, &wire, &challenges);
            assert_eq!(value.terms.len(), sumcheck_pads(n));
            assert_eq!(value.eval(&pads), Some(end));
            // No sent value is the clear one, and none is free.
            for (i, (m, c)) in wire.iter().zip(&clear).enumerate() {
                assert!(m[0] != c[0] && m[1] != c[1], "round {i}");
                for side in 0..2 {
                    let mut bad = wire.clone();
                    bad[i][side] = bad[i][side].add(E4::ONE);
                    assert_ne!(verify(claim, &bad, &challenges).eval(&pads), Some(end));
                }
            }
            // Every pad enters the end equation with a nonzero coefficient.
            assert!(value.terms.iter().all(|t| t.1 != E4::ZERO));
            for k in 0..pads.len() {
                let mut other = pads.clone();
                other[k] = other[k].add(E4::ONE);
                assert_ne!(value.eval(&other), Some(end), "pad {k}");
            }

            // Perfect hiding of the rounds. Take any other summand with the
            // same sum. Pads exist, one pair a round and determined by the
            // round's two messages, under which it produces this very wire.
            // They are a bijective image of the original pads, so uniform
            // pads give the same distribution of messages for both.
            let mut w2 = draw(&mut tr, 1 << n);
            let sum2 = l.iter().zip(&w2).fold(E4::ZERO, |s, (a, b)| s.add(a.mul(*b)));
            w2[0] = w2[0].add(claim.sub(sum2).mul(l[0].inv().unwrap()));
            let (_, clear2, end2) = prove(l.clone(), w2.clone(), &pads, &challenges);
            assert_ne!(end2, end);
            let mut pads2 = Vec::with_capacity(pads.len());
            let mut masker = Masker::default();
            for (i, &x) in challenges.iter().enumerate() {
                // zero + shift + a = m0 and two + shift - 3a + 2b = m2.
                let a = wire[i][0].sub(clear2[i][0]).sub(masker.shift);
                let b = wire[i][1]
                    .sub(clear2[i][1])
                    .sub(masker.shift)
                    .add(a.scale(3))
                    .scale(P60.div_ceil(2));
                assert_eq!(masker.send(clear2[i][0], clear2[i][1], a, b), wire[i]);
                masker.bind(x, a, b);
                pads2.extend([a, b]);
            }
            let (wire2, _, _) = prove(l.clone(), w2, &pads2, &challenges);
            assert_eq!(wire2, wire);
            assert_eq!(value.eval(&pads2), Some(end2));
            assert_ne!(pads2, pads);
        }
    }

    /// Cofactor of `eq(p, .) l w` in the first variable at 0 and 2, the
    /// other variables summed with their equality weights.
    fn cofactor_grid(l: &[E4], w: &[E4], rest: &[E4]) -> [E4; 2] {
        let mut out = [E4::ZERO; 2];
        for (i, (a, b)) in l.chunks_exact(2).zip(w.chunks_exact(2)).enumerate() {
            let weight = eq_index(rest, i);
            out[0] = out[0].add(weight.mul(a[0]).mul(b[0]));
            let at = |v: &[E4]| v[1].add(v[1]).sub(v[0]);
            out[1] = out[1].add(weight.mul(at(a)).mul(at(b)));
        }
        out
    }

    /// Messages, true cofactors, and `l(r) w(r)`. `start` is the prover's
    /// value of the first shift.
    fn prove_cofactor(
        mut l: Vec<E4>,
        mut w: Vec<E4>,
        point: &[E4],
        start: E4,
        pads: &[E4],
        challenges: &[E4],
    ) -> (Vec<[E4; 2]>, Vec<[E4; 2]>, E4) {
        let mut masker = CofactorMasker { shift: start };
        let (mut wire, mut clear) = (Vec::new(), Vec::new());
        for (i, &x) in challenges.iter().enumerate() {
            let [zero, two] = cofactor_grid(&l, &w, &point[i + 1..]);
            clear.push([zero, two]);
            let (a, b) = (pads[2 * i], pads[2 * i + 1]);
            wire.push(masker.send(point[i], zero, two, a, b));
            masker.bind(point[i], x, a, b);
            fold(&mut l, x);
            fold(&mut w, x);
        }
        (wire, clear, l[0].mul(w[0]))
    }

    fn verify_cofactor(claim: &Aff, point: &[E4], wire: &[[E4; 2]], challenges: &[E4]) -> Aff {
        let mut state = Cofactor::new(claim);
        for (i, (m, &x)) in wire.iter().zip(challenges).enumerate() {
            let p = point[i];
            let k = 2 * i as u32;
            state.round(p, p.inv().unwrap(), m[0], m[1], x, k, k + 1);
        }
        state.claim()
    }

    #[test]
    fn cofactor_rounds_carry_a_hidden_claim_to_a_hidden_end_value() {
        let mut tr = Transcript::new(&[31; 32], &[32; 32]);
        for n in 1..=6usize {
            let draw = |tr: &mut Transcript, k: usize| -> Vec<E4> {
                (0..k).map(|_| tr.draw_e4(b"v")).collect()
            };
            let l = draw(&mut tr, 1 << n);
            let w = draw(&mut tr, 1 << n);
            let point = draw(&mut tr, n);
            let sum = |w: &[E4]| {
                (0..1usize << n).fold(E4::ZERO, |s, i| {
                    s.add(eq_index(&point, i).mul(l[i]).mul(w[i]))
                })
            };
            let total = sum(&w);
            let challenges = draw(&mut tr, n);
            // Pads 0..2n mask the rounds. The last pad hides the claim:
            // the verifier knows it only as `sent - kappa * pad`.
            let mut pads = draw(&mut tr, 2 * n + 1);
            let hide = 2 * n;
            let kappa = tr.draw_e4(b"kappa");
            let claim = Aff::public(total.add(kappa.mul(pads[hide])))
                .sub(&Aff::pad(hide as u32, kappa));
            assert_eq!(claim.eval(&pads), Some(total));
            let start = claim.c.sub(total);

            let (wire, clear, end) = prove_cofactor(l.clone(), w.clone(), &point, start, &pads, &challenges);
            let value = verify_cofactor(&claim, &point, &wire, &challenges);
            assert_eq!(value.eval(&pads), Some(end));
            for (i, (m, c)) in wire.iter().zip(&clear).enumerate() {
                assert!(m[0] != c[0] && m[1] != c[1], "round {i}");
                for side in 0..2 {
                    let mut bad = wire.clone();
                    bad[i][side] = bad[i][side].add(E4::ONE);
                    let got = verify_cofactor(&claim, &point, &bad, &challenges);
                    assert_ne!(got.eval(&pads), Some(end), "round {i}");
                }
            }
            // A claim that is off by one ends in a false equation.
            let off = claim.clone().add_public(E4::ONE);
            assert_ne!(verify_cofactor(&off, &point, &wire, &challenges).eval(&pads), Some(end));

            // Another summand, with another sum, has pads under which the
            // verifier sees the same claim constant and the same wire.
            let w2 = draw(&mut tr, 1 << n);
            let total2 = sum(&w2);
            assert_ne!(total2, total);
            pads[hide] = claim.c.sub(total2).mul(kappa.inv().unwrap());
            assert_eq!(claim.eval(&pads), Some(total2));
            let start2 = claim.c.sub(total2);
            let (_, clear2, end2) = prove_cofactor(l.clone(), w2.clone(), &point, start2, &pads, &challenges);
            let mut masker = CofactorMasker { shift: start2 };
            for (i, &x) in challenges.iter().enumerate() {
                let p = point[i];
                // zero + shift - a p = m0, two + shift + a (2 - p) + 2 b = m2.
                let a = clear2[i][0].add(masker.shift).sub(wire[i][0]).mul(p.inv().unwrap());
                let b = wire[i][1]
                    .sub(clear2[i][1])
                    .sub(masker.shift)
                    .sub(a.mul(E4::from_scalar(2).sub(p)))
                    .scale(P60.div_ceil(2));
                assert_eq!(masker.send(p, clear2[i][0], clear2[i][1], a, b), wire[i]);
                masker.bind(p, x, a, b);
                pads[2 * i] = a;
                pads[2 * i + 1] = b;
            }
            let (wire2, _, _) = prove_cofactor(l.clone(), w2, &point, start2, &pads, &challenges);
            assert_eq!(wire2, wire);
            assert_eq!(value.eval(&pads), Some(end2));
        }
    }
}
