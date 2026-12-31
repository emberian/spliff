//! One schedule for the clear and the hiding link transcript.
//!
//! In the hiding transcript every value that depends on the witness is
//! sent under a committed pad:
//! - a claimed evaluation `v` goes out as `v + pad`;
//! - a sumcheck over `n` variables is run on `f + G` with
//!   `G = c0 + sum_i 2^(i-n+1) g_i(X_i)`, each `g_i` a zero-sum univariate
//!   with one pad per degree, so a round message is uniform given the
//!   previous ones and the first message hides the claimed sum;
//! - a final evaluation `v` at the sumcheck point goes out as
//!   `(1 - x) v + x pad` for one more sumcheck variable `x`. The summand is
//!   multiplied by `1 - X`, which removes the pads from the Boolean sum, so
//!   products of final evaluations are checked on the sent values.
//! The verifier keeps each hidden quantity as an [`Aff`]. Its checks on
//! them become obligations in the [`Ledger`], which the owner of the pad
//! commitment discharges.
use super::{interpolate, Channel, Query, Work, F};
use crate::hiding::{Aff, Ledger};
use alloc::{vec, vec::Vec};
use spliff_core::{
    field::{pow60, P60},
    Transcript,
};

#[derive(Clone, Copy)]
enum Mode<'a> {
    /// Messages pass through unchanged. No pad exists.
    Clear,
    /// The channel reads the wire.
    Verify,
    /// The channel answers with the prover's values. These pads make the wire.
    Prove(&'a [F]),
    /// Count pads. No channel call, no check.
    Dry,
}

struct Null;
impl Channel for Null {
    fn value(&mut self, _: Query<'_>) -> Option<F> {
        None
    }
    fn start(&mut self, _: Work<'_>) -> Option<()> {
        None
    }
    fn round(&mut self, _: usize) -> Option<Vec<F>> {
        None
    }
    fn bind(&mut self, _: F) {}
}

pub struct Session<'a> {
    io: &'a mut dyn Channel,
    mode: Mode<'a>,
    next: u32,
    grid: Vec<F>,
    /// The hiding prover's messages, in wire order.
    pub wire: Vec<F>,
    pub ledger: Ledger,
}

/// A sumcheck in progress.
pub struct Reduced {
    pub r: Vec<F>,
    claim: Aff,
    /// Claim on `f + G` after the latest round.
    public: F,
    /// Constant part of the next round's mask.
    shift: Aff,
    c0: Option<u32>,
    total: usize,
}

/// `1 - 2X`, then `X (X - 1) X^k`: a basis of the zero-sum polynomials
/// of degree at most `d`.
fn zero_sum(d: usize, x: F) -> impl ExactSizeIterator<Item = F> {
    let mut power = x.mul(x.sub(F::ONE));
    (0..d).map(move |i| {
        if i == 0 {
            F::ONE.sub(x.add(x))
        } else {
            let term = power;
            power = power.mul(x);
            term
        }
    })
}

impl<'a> Session<'a> {
    fn new(io: &'a mut dyn Channel, mode: Mode<'a>) -> Self {
        Self {
            io,
            mode,
            next: 0,
            grid: Vec::new(),
            wire: Vec::new(),
            ledger: Ledger::default(),
        }
    }
    pub fn clear(io: &'a mut dyn Channel) -> Self {
        Self::new(io, Mode::Clear)
    }
    pub fn verify(io: &'a mut dyn Channel) -> Self {
        Self::new(io, Mode::Verify)
    }
    /// `io` answers with unmasked values. `pads` must hold at least
    /// [`super::pad_count`] committed elements.
    pub fn prove(io: &'a mut dyn Channel, pads: &'a [F]) -> Self {
        Self::new(io, Mode::Prove(pads))
    }
    pub(super) fn count(run: impl FnOnce(&mut Session<'_>) -> Option<()>) -> Option<usize> {
        let mut null = Null;
        let mut session = Session::new(&mut null, Mode::Dry);
        run(&mut session)?;
        Some(session.next as usize)
    }

    pub fn masked(&self) -> bool {
        !matches!(self.mode, Mode::Clear)
    }
    pub(super) fn proving(&self) -> bool {
        matches!(self.mode, Mode::Prove(_))
    }
    fn dry(&self) -> bool {
        matches!(self.mode, Mode::Dry)
    }
    /// Pads consumed so far.
    pub fn pads(&self) -> usize {
        self.next as usize
    }
    pub fn alloc(&mut self) -> u32 {
        let index = self.next;
        self.next = index.checked_add(1).expect("pad index overflow");
        index
    }
    /// The prover's value of the running claim on `f`. Zero for every
    /// other party.
    pub fn current(&self, st: &Reduced) -> Option<F> {
        let Mode::Prove(pads) = self.mode else {
            return Some(F::ZERO);
        };
        if st.r.is_empty() {
            return st.claim.eval(pads);
        }
        Some(st.public.sub(st.shift.eval(pads)?.scale(2)))
    }
    /// The prover's own value of a query. Zero for every other party.
    pub fn truth(&mut self, q: Query<'_>) -> Option<F> {
        match self.mode {
            Mode::Prove(_) => self.io.value(q),
            _ => Some(F::ZERO),
        }
    }

    /// A claimed evaluation, under a one-time pad when hiding.
    pub fn send(&mut self, tr: &mut Transcript, q: Query<'_>) -> Option<Aff> {
        if !self.masked() {
            let v = self.io.value(q)?;
            tr.absorb_e4(&v);
            return Some(Aff::public(v));
        }
        let k = self.alloc();
        let w = match self.mode {
            Mode::Prove(pads) => {
                let w = self.io.value(q)?.add(*pads.get(k as usize)?);
                self.wire.push(w);
                w
            }
            Mode::Dry => F::ZERO,
            _ => self.io.value(q)?,
        };
        tr.absorb_e4(&w);
        Some(Aff::pad(k, F::ZERO.sub(F::ONE)).add_public(w))
    }

    /// Send `(1 - x) v + x pad_k` and return it with the hidden `v`.
    pub fn blind(
        &mut self,
        tr: &mut Transcript,
        x: F,
        k: u32,
        v: F,
    ) -> Option<(F, Aff)> {
        let keep = F::ONE.sub(x);
        let w = match self.mode {
            Mode::Prove(pads) => {
                let w = keep.mul(v).add(x.mul(*pads.get(k as usize)?));
                self.wire.push(w);
                w
            }
            Mode::Verify => self.io.value(Query::At(0, 0))?,
            Mode::Dry => F::ZERO,
            Mode::Clear => return None,
        };
        tr.absorb_e4(&w);
        Some((w, Aff::pad(k, F::ZERO.sub(x)).add_public(w).scale(keep.inv()?)))
    }

    /// Require `aff == 0`.
    pub fn oblige(&mut self, tr: &mut Transcript, aff: &Aff) -> Option<()> {
        match self.mode {
            Mode::Dry => return Some(()),
            Mode::Prove(pads) if aff.eval(pads)? != F::ZERO => return None,
            _ => {}
        }
        self.ledger.oblige(tr, aff)
    }

    /// Open a sumcheck of `n` rounds of degree `d` on a hidden claim, plus
    /// a masking round of degree `extra` when that is nonzero. Any
    /// sumcheck of a hiding transcript can run on [`Self::begin`],
    /// [`Self::step`] and [`Self::finish`] with its own round polynomials.
    pub fn begin(
        &mut self,
        tr: &mut Transcript,
        tag: &[u8],
        claim: Aff,
        n: usize,
        d: usize,
        extra: usize,
    ) -> Reduced {
        tr.absorb_bytes(b"sumcheck", tag);
        tr.absorb_u64(n as u64);
        tr.absorb_u64(d as u64);
        tr.absorb_e4(&claim.c);
        let total = n + usize::from(extra > 0);
        let mut st = Reduced {
            r: Vec::with_capacity(total),
            claim,
            public: F::ZERO,
            shift: Aff::default(),
            c0: None,
            total,
        };
        if self.masked() {
            tr.absorb_u64(extra as u64);
            if total > 0 {
                let k = self.alloc();
                st.c0 = Some(k);
                st.shift = Aff::pad(k, F::from_scalar(pow60(2, total as u64 - 1)));
                if let Mode::Prove(_) = self.mode {
                    let pads = n * d + extra;
                    st.shift.terms.reserve(pads);
                    self.wire.reserve(pads + total);
                }
            }
        }
        st
    }

    pub(super) fn reduce(
        &mut self,
        tr: &mut Transcript,
        work: Work<'_>,
        claim: Aff,
        n: usize,
        d: usize,
        extra: usize,
    ) -> Option<Reduced> {
        let tag: &[u8] = match &work {
            Work::Index(..) => b"index",
            Work::Address(..) => b"address",
            Work::Time => b"time",
            Work::Rows(..) => b"row",
            Work::Projection(..) => b"projection",
        };
        let st = self.begin(tr, tag, claim, n, d, extra);
        if !self.dry() {
            self.io.start(work)?;
        }
        self.reduce_started(tr, st, n, d, extra)
    }

    pub(super) fn reduce_rows(
        &mut self,
        tr: &mut Transcript,
        rows: &mut [super::Term],
        claim: Aff,
        n: usize,
        d: usize,
        extra: usize,
    ) -> Option<Reduced> {
        let st = self.begin(tr, b"row", claim, n, d, extra);
        if !self.dry() {
            self.io.start(Work::Rows(rows))?;
        }
        // The prover channel now owns the coefficients. Keep the factor
        // positions for Query::At but let binding retire the full columns.
        // The verifier still evaluates every coefficient independently.
        if self.proving() {
            let empty = alloc::sync::Arc::new(Vec::new());
            for row in rows.iter_mut().rev() {
                let Some(super::Factor::Projected(weights)) = row.factors.first_mut() else {
                    break;
                };
                *weights = empty.clone();
            }
        }
        self.reduce_started(tr, st, n, d, extra)
    }

    fn reduce_started(
        &mut self,
        tr: &mut Transcript,
        mut st: Reduced,
        n: usize,
        d: usize,
        extra: usize,
    ) -> Option<Reduced> {
        let mut y = core::mem::take(&mut self.grid);
        y.clear();
        if matches!(self.mode, Mode::Prove(_) | Mode::Clear) {
            y.reserve(d.max(extra).checked_add(1)?);
        }
        for _ in 0..n {
            if self.dry() {
                y.resize(d.checked_add(1)?, F::ZERO);
            } else {
                // Check the initial claim independently. Subsequent rounds
                // use only the previous interpolation, before masking.
                let claim = match self.mode {
                    Mode::Prove(_) if !st.r.is_empty() => Some(self.current(&st)?),
                    Mode::Clear if !st.r.is_empty() => Some(st.public),
                    _ => None,
                };
                y = self.io.round_with_claim(d, y, claim)?;
            }
            let x = self.round(tr, &mut st, d, &mut y)?;
            if !self.dry() {
                self.io.bind(x);
            }
        }
        self.grid = y;
        Some(st)
    }

    fn round(&mut self, tr: &mut Transcript, st: &mut Reduced, d: usize, y: &mut [F]) -> Option<F> {
        if y.len() != d.checked_add(1)? || d == 0 || st.r.len() >= st.total {
            return None;
        }
        let first = st.r.is_empty();
        let masked = self.masked();
        let start = self.next;
        if masked {
            self.next = start.checked_add(u32::try_from(d).ok()?)?;
        }
        let pads = start..self.next;
        if let Mode::Prove(secret) = self.mode {
            let shift = st.shift.eval(secret)?;
            for (t, v) in y.iter_mut().enumerate() {
                let mut mask = shift;
                for (k, b) in pads.clone().zip(zero_sum(d, F::from_scalar(t as u64))) {
                    mask = mask.add(b.mul(*secret.get(k as usize)?));
                }
                *v = v.add(mask);
            }
            self.wire.extend_from_slice(y);
        }
        for v in y.iter() {
            tr.absorb_e4(v);
        }
        let sum = y[0].add(y[1]);
        if first {
            // sum over the cube of f + G = claim + 2^total c0.
            let mut e = st.claim.clone().add_public(F::ZERO.sub(sum));
            if let Some(k) = st.c0 {
                e = e.add(&Aff::pad(k, F::from_scalar(pow60(2, st.total as u64))));
            }
            self.oblige(tr, &e)?;
        } else if !self.dry() && sum != st.public {
            return None;
        }
        let x = tr.draw_e4(b"variable");
        st.public = interpolate(y, x);
        if masked {
            let mut next = core::mem::take(&mut st.shift);
            next.terms.extend(pads.zip(zero_sum(d, x)));
            st.shift = next.scale(F::from_scalar(P60.div_ceil(2)));
        }
        st.r.push(x);
        Some(x)
    }

    /// Mask a prover-supplied grid in place. The caller can keep the
    /// evaluations of a fixed-degree round on the stack.
    pub fn prove_step(
        &mut self,
        tr: &mut Transcript,
        st: &mut Reduced,
        grid: &mut [F],
    ) -> Option<F> {
        let Mode::Prove(_) = self.mode else {
            return None;
        };
        self.round(tr, st, grid.len().checked_sub(1)?, grid)
    }

    /// One round whose polynomial the caller supplies: the prover as the
    /// true evaluations at `0..=d`, computed with its pads at hand. The
    /// verifier reads the round from the channel. Returns the coin.
    pub fn step(
        &mut self,
        tr: &mut Transcript,
        st: &mut Reduced,
        d: usize,
        poly: impl FnOnce(&[F]) -> Option<Vec<F>>,
    ) -> Option<F> {
        let mut y = match self.mode {
            Mode::Prove(pads) => poly(pads)?,
            Mode::Dry => vec![F::ZERO; d + 1],
            Mode::Verify | Mode::Clear => self.io.round(d)?,
        };
        self.round(tr, st, d, &mut y)
    }

    /// The masking variable: one more round whose polynomial the caller
    /// computes from final evaluations and their pads.
    pub fn extra(
        &mut self,
        tr: &mut Transcript,
        st: &mut Reduced,
        d: usize,
        poly: impl FnOnce(&[F]) -> Option<Vec<F>>,
    ) -> Option<F> {
        if !self.masked() {
            return None;
        }
        let x = self.step(tr, st, d, poly)?;
        // At zero the sent evaluations would be the true ones.
        (x != F::ZERO).then_some(x)
    }

    // Link reductions keep their largest grid for the final masking
    // variable. Gram supplies the preceding quadratic rounds on the stack.
    pub(super) fn extra_grid(
        &mut self,
        tr: &mut Transcript,
        st: &mut Reduced,
        d: usize,
        fill: impl FnOnce(&[F], &mut [F]) -> Option<()>,
    ) -> Option<F> {
        let Mode::Prove(pads) = self.mode else {
            return self.extra(tr, st, d, |_| None);
        };
        let mut local = [F::ZERO; 4];
        let mut saved = core::mem::take(&mut self.grid);
        let grid = if d < local.len() {
            &mut local[..=d]
        } else {
            saved.clear();
            saved.resize(d.checked_add(1)?, F::ZERO);
            &mut saved[..]
        };
        fill(pads, grid)?;
        let x = self.round(tr, st, d, grid)?;
        self.grid = saved;
        (x != F::ZERO).then_some(x)
    }

    /// Gram and Twist mask the product of two final evaluations with
    /// the same cubic (1-X) ((1-X)f + Xp) ((1-X)g + Xq).
    pub(crate) fn extra_product(
        &mut self,
        tr: &mut Transcript,
        st: &mut Reduced,
        [f, g]: [F; 2],
        [a, b]: [u32; 2],
    ) -> Option<F> {
        self.extra_grid(tr, st, 3, |pads, grid| {
            let p = *pads.get(a as usize)?;
            let q = *pads.get(b as usize)?;
            for (t, value) in grid.iter_mut().enumerate() {
                let t = t as u64;
                let keep = spliff_core::field::sub60(1, t);
                let u = f.scale(keep).add(p.scale(t));
                let v = g.scale(keep).add(q.scale(t));
                *value = u.mul(v).scale(keep);
            }
            Some(())
        })
    }

    /// The point and the hidden value of `f` there.
    pub fn finish(&self, st: Reduced) -> Option<(Vec<F>, Aff)> {
        if st.r.len() != st.total {
            return None;
        }
        if st.total == 0 {
            return Some((st.r, st.claim));
        }
        let mut v = Aff::public(st.public);
        if self.masked() {
            v = v.sub(&st.shift.scale(F::from_scalar(2)));
        }
        Some((st.r, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_sum_basis_spans_degree_d_with_zero_boolean_sum() {
        let mut tr = Transcript::new(&[5; 32], &[6; 32]);
        for d in 1..=16 {
            for (a, b) in zero_sum(d, F::ZERO).zip(zero_sum(d, F::ONE)) {
                assert_eq!(a.add(b), F::ZERO);
            }
            // The d basis polynomials are independent: the leading one has
            // exact degree d, and each prefix is the basis for a lower d.
            let x = tr.draw_e4(b"x");
            let at: Vec<_> = zero_sum(d, x).collect();
            assert_eq!(at.len(), d);
            assert!(at[..d - 1].iter().copied().eq(zero_sum(d - 1, x)));
            let mut grid: Vec<_> = (0..=d as u64)
                .map(|t| zero_sum(d, F::from_scalar(t)).last().unwrap())
                .collect();
            if d > 1 {
                let mut short = grid[..d].to_vec();
                assert_ne!(interpolate(&mut short, x), at[d - 1]);
            }
            assert_eq!(interpolate(&mut grid, x), at[d - 1]);
        }
    }

    /// A sumcheck of sum_b a(b) over n variables, sent under pads, with
    /// the masking variable hiding the final a(r).
    struct Table(Vec<F>);
    impl Channel for Table {
        fn value(&mut self, _: Query<'_>) -> Option<F> {
            self.0.first().copied()
        }
        fn start(&mut self, _: Work<'_>) -> Option<()> {
            Some(())
        }
        fn round(&mut self, d: usize) -> Option<Vec<F>> {
            let at = |t: u64| {
                self.0.chunks_exact(2).fold(F::ZERO, |s, p| {
                    s.add(p[0].add(p[1].sub(p[0]).scale(t)))
                })
            };
            Some((0..=d as u64).map(at).collect())
        }
        fn bind(&mut self, x: F) {
            self.0 = self
                .0
                .chunks_exact(2)
                .map(|p| p[0].add(x.mul(p[1].sub(p[0]))))
                .collect();
        }
    }
    struct Wire<'a>(&'a [F]);
    impl Channel for Wire<'_> {
        fn value(&mut self, _: Query<'_>) -> Option<F> {
            let (v, rest) = self.0.split_first()?;
            self.0 = rest;
            Some(*v)
        }
        fn start(&mut self, _: Work<'_>) -> Option<()> {
            Some(())
        }
        fn round(&mut self, d: usize) -> Option<Vec<F>> {
            (0..=d).map(|_| self.value(Query::At(0, 0))).collect()
        }
        fn bind(&mut self, _: F) {}
    }

    fn run(sess: &mut Session<'_>, tr: &mut Transcript, n: usize, sum: F) -> Option<()> {
        // The claim itself arrives under a pad.
        let claim = sess.send(tr, Query::At(0, 0))?;
        let _ = sum;
        let mut st = sess.reduce(tr, Work::Time, claim, n, 1, 2)?;
        let rho = sess.alloc();
        let a = sess.truth(Query::At(0, 0))?;
        let x = sess.extra(tr, &mut st, 2, |pads| {
            let rho = *pads.get(rho as usize)?;
            Some(
                (0..3u64)
                    .map(|t| {
                        let t = F::from_scalar(t);
                        let keep = F::ONE.sub(t);
                        keep.mul(keep.mul(a).add(t.mul(rho)))
                    })
                    .collect(),
            )
        })?;
        let (sent, _) = sess.blind(tr, x, rho, a)?;
        let (_, end) = sess.finish(st)?;
        sess.oblige(tr, &end.add_public(F::ZERO.sub(F::ONE.sub(x).mul(sent))))
    }

    #[test]
    fn hiding_sumcheck_completes_and_rejects_every_changed_message() {
        let mut coins = Transcript::new(&[7; 32], &[8; 32]);
        for n in 0..5usize {
            let table: Vec<_> = (0..1 << n).map(|_| coins.draw_e4(b"a")).collect();
            let sum = table.iter().fold(F::ZERO, |s, &v| s.add(v));
            let count = Session::count(|s| run(s, &mut coins.clone(), n, F::ZERO)).unwrap();
            // claim pad, c0, one pad per linear round, two for the masking round, rho
            assert_eq!(count, 1 + 1 + n + 2 + 1);
            let draw = |seed: u8| {
                let mut tr = Transcript::new(&[seed; 32], &[n as u8; 32]);
                (0..count).map(|_| tr.draw_e4(b"pad")).collect::<Vec<_>>()
            };
            let prove = |pads: &[F]| {
                // The first value sent is the sum, so answer it before binding.
                struct Sum(Table, F, bool);
                impl Channel for Sum {
                    fn value(&mut self, q: Query<'_>) -> Option<F> {
                        if core::mem::take(&mut self.2) {
                            Some(self.1)
                        } else {
                            self.0.value(q)
                        }
                    }
                    fn start(&mut self, w: Work<'_>) -> Option<()> {
                        self.0.start(w)
                    }
                    fn round(&mut self, d: usize) -> Option<Vec<F>> {
                        self.0.round(d)
                    }
                    fn bind(&mut self, x: F) {
                        self.0.bind(x)
                    }
                }
                let mut io = Sum(Table(table.clone()), sum, true);
                let mut sess = Session::prove(&mut io, pads);
                let mut tr = Transcript::new(&[9; 32], &[9; 32]);
                run(&mut sess, &mut tr, n, sum).unwrap();
                assert_eq!(sess.pads(), count);
                (sess.wire, sess.ledger)
            };
            let check = |wire: &[F], pads: &[F]| {
                let mut io = Wire(wire);
                let mut sess = Session::verify(&mut io);
                let mut tr = Transcript::new(&[9; 32], &[9; 32]);
                run(&mut sess, &mut tr, n, sum)?;
                let ledger = sess.ledger;
                let lhs = ledger
                    .pads
                    .iter()
                    .zip(pads)
                    .fold(F::ZERO, |v, (&k, &p)| v.add(k.mul(p)));
                (io.0.is_empty() && lhs == ledger.rhs).then_some(())
            };
            let (pads, other) = (draw(1), draw(2));
            let (wire, ledger) = prove(&pads);
            assert!(check(&wire, &pads).is_some());
            assert_eq!(ledger.pads.len(), count);
            // Fresh pads change every message of the same statement.
            let (again, _) = prove(&other);
            assert!(check(&again, &other).is_some());
            assert_eq!(wire.len(), again.len());
            assert!(wire.iter().zip(&again).all(|(a, b)| a != b));
            for i in 0..wire.len() {
                let mut bad = wire.clone();
                bad[i] = bad[i].add(F::ONE);
                assert!(check(&bad, &pads).is_none(), "message {i} of {n} rounds");
            }
            // The transcript does not determine the pads' equation: other pads fail.
            assert!(check(&wire, &other).is_none());
        }
    }
}
