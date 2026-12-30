//! Pads stored as digits of a committed vector, and the sumcheck rounds
//! sent under them by the folded protocol.
//!
//! A pad holds four uniformly sampled field limbs. Ordinary pad banks
//! use four balanced 15-bit digits per limb. Column partials use six
//! balanced 10-bit digits per limb and transpose the digit bank so that
//! recomposition commutes with the negacyclic fold.
//!
//! A tree commits its sumcheck pads at the top. The next layer reads
//! them with chosen linear weights. The final column fold includes a
//! separate commitment to the last bank. Each commitment also has fresh
//! blinding coordinates of zero functional weight.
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
    pub const WIDE: Self = Self {
        bits: 15,
        digits: 4,
    };
    /// Six 10-bit digits per limb keep the folded column pads short.
    pub const PARTIAL: Self = Self {
        bits: 10,
        digits: 6,
    };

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
        if !(1..=16).contains(&self.bits)
            || !(1..=PM60_D / 4).contains(&self.digits)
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
        let at = u32::try_from(2 * j)
            .ok()
            .and_then(|i| first.checked_add(i))
            .filter(|&i| i < u32::MAX)
            .expect("pad index overflow");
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
        for codec in [PadCodec::PARTIAL, PadCodec::WIDE] {
            let mut data = [[1; PM60_D]; 3];
            let mut remaining = 17;
            assert!(codec
                .draw(&mut data, &mut |bytes| {
                    remaining -= 1;
                    bytes.fill(1);
                    (remaining > 0).then_some(())
                })
                .is_none());
            assert_eq!(data, [[0; PM60_D]; 3]);
            data.fill([1; PM60_D]);
            let mut remaining = 2;
            assert!(codec
                .blind(&mut data, &mut |bytes| {
                    remaining -= 1;
                    bytes.fill(1);
                    (remaining > 0).then_some(())
                })
                .is_none());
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
        for (codec, want) in [(PadCodec::WIDE, 51), (PadCodec::PARTIAL, 76)] {
            assert_eq!(codec.blind_rings(PCS_RANK), want);
            assert_eq!(
                codec.per_ring() * codec.coords() + PM60_D % codec.coords(),
                PM60_D
            );
        }
        assert_eq!(
            (PadCodec::WIDE.per_ring(), PadCodec::PARTIAL.per_ring()),
            (4, 2)
        );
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
        for codec in [PadCodec::WIDE, PadCodec::PARTIAL] {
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
            assert!(data[..3]
                .iter()
                .all(|ring| ring[used..].iter().all(|&d| d == 0)));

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
            let eq =
                |r: &[E4]| -> Vec<E4> { (0..1usize << r.len()).map(|i| eq_index(r, i)).collect() };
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
        for codec in [PadCodec::WIDE, PadCodec::PARTIAL] {
            let shift = (0..codec.digits).fold(0, |v, d| {
                add60(
                    v,
                    mul60(1 << (codec.bits as usize * d), 1 << (codec.bits - 1)),
                )
            });
            for v in [
                0u64,
                1,
                4095,
                4096,
                32767,
                32768,
                (1 << 59) + 12345,
                P60 - 1,
            ] {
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
            let claim = l
                .iter()
                .zip(&w)
                .fold(E4::ZERO, |s, (a, b)| s.add(a.mul(*b)));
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
            let sum2 = l
                .iter()
                .zip(&w2)
                .fold(E4::ZERO, |s, (a, b)| s.add(a.mul(*b)));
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
}
