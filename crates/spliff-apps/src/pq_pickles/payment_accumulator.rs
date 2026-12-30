//! Two-row proofs of payment reachability.
//! The circuit checks denomination counts and balance changes. The host
//! verifies predecessor receipts and resets the private response norm.
//!
//! The step debits one account and credits the other by 1, 4 or 10.
//! Three denomination counts suffice to describe a segment. Concatenation
//! adds counts. Conversely any satisfying row expands to that many payments
//! in any order because both balances are monotone between checked endpoints.
//!
//! Each extension checks its predecessor natively, folds its actual PM60
//! response into a private balanced-digit accumulator, then opens both rows in
//! one freshly masked PM60 column. A merge does the same with two
//! adjacent segments. The proof binds the two child identifiers and reset
//! image digest as context. A tip alone proves payment reachability. Checking
//! specific children requires their receipts, and checking the private reset
//! requires the prover state. This does not certify transaction order or
//! signatures.
pub use super::fold::{ResetNorm, RESET_INF};
use super::*;
pub use wire::{PaymentReceipt, State, TIP_BYTES};
use wire::{Segment, NAME};

impl PaymentReceipt {
    fn id(&self, opening: &OpeningSummary) -> Digest {
        *blake3::Hasher::new_derive_key("spliff/payment-scan/child/v1")
            .update(&opening.target_digest)
            .update(&self.statement)
            .update(&self.proof)
            .finalize()
            .as_bytes()
    }
}

const DENOM: [u64; 3] = [1, 4, 10];
const PUBLIC: u32 = 5 * 64;
const HINTS: u32 = 3 * 64 + 3 * 2 + 2 * 7 * 4;
pub(super) const WIDTH: u32 = 2 + PUBLIC + HINTS;
const _: () = assert!(WIDTH == 9 * 64);

impl State {
    pub fn pay(self, amount: u64) -> Result<Self> {
        if !DENOM.contains(&amount) {
            return Err("expected a payment of 1, 4 or 10".into());
        }
        Ok(Self {
            debit: self.debit.checked_sub(amount).ok_or("insufficient funds")?,
            credit: self.credit.checked_add(amount).ok_or("credit overflow")?,
        })
    }
}

impl Segment {
    fn words(self) -> [u64; 5] {
        [
            self.start.debit,
            self.start.credit,
            self.end.debit,
            self.end.credit,
            self.steps,
        ]
    }
}

#[derive(Clone, Copy)]
struct Summary {
    span: Segment,
    counts: [u64; 3],
}

impl Summary {
    fn empty(start: State) -> Self {
        Self {
            span: Segment {
                start,
                end: start,
                steps: 0,
            },
            counts: [0; 3],
        }
    }
    fn payment(start: State, amount: u64) -> Result<Self> {
        let end = start.pay(amount)?;
        Ok(Self {
            span: Segment {
                start,
                end,
                steps: 1,
            },
            counts: DENOM.map(|v| u64::from(v == amount)),
        })
    }
    fn join(self, next: Self) -> Result<Self> {
        if self.span.end != next.span.start {
            return Err("non-adjacent payment segments".into());
        }
        let steps = self
            .span
            .steps
            .checked_add(next.span.steps)
            .ok_or("depth overflow")?;
        let mut counts = self.counts;
        for (x, y) in counts.iter_mut().zip(next.counts) {
            *x = x.checked_add(y).ok_or("count overflow")?;
        }
        Ok(Self {
            span: Segment {
                start: self.span.start,
                end: next.span.end,
                steps,
            },
            counts,
        })
    }
    fn write(self, row: &mut Row) {
        let [a, b, c] = self.counts;
        for x in self.counts {
            row.put(x, 64);
        }
        for i in 1..4 {
            let mask = (1 << (16 * i)) - 1;
            row.put(((a & mask) + (b & mask) + (c & mask)) >> (16 * i), 2);
        }
        for v in [self.span.end.debit, self.span.start.credit] {
            for i in 1..8 {
                let mask = (1 << (8 * i)) - 1;
                let sum = (v & mask) + (a & mask) + 4 * (b & mask) + 10 * (c & mask);
                row.put(sum >> (8 * i), 4);
            }
        }
    }
}

// Sum of three 16-bit limbs has a two-bit carry. The weighted byte
// sum including the previous carry is at most 16*255 + 15 = 4095.
// No outgoing carry on the last limb: all three equalities hold in Z.
fn payment_table() -> TableSpec {
    let mut t = table("payment-counts", HINTS);
    t.public_ties = PUBLIC;
    t.num_wires += PUBLIC;
    for op in &mut t.forward_schedule {
        if let BitSliceOp::Hint { dst, .. } = op {
            *dst += PUBLIC;
        }
    }
    // Public words: debit, credit, new debit, new credit, length.
    // Private words: counts of 1, 4, 10, followed by limb carries.
    let mut base = 2 + 8 * 64;
    let mut equation = |terms: &[(u32, i8)], bits: u32, carry: u32| {
        for i in 0..64 / bits {
            let mut row = vec![];
            for &(word, k) in terms {
                row.extend((0..bits).map(|j| (2 + word * 64 + i * bits + j, k, j as u8)));
            }
            if i != 0 {
                row.extend((0..carry).map(|j| (base - carry + j, 1, j as u8)));
            }
            if (i + 1) * bits != 64 {
                row.extend((0..carry).map(|j| (base + j, -1, (bits + j) as u8)));
                base += carry;
            }
            t.constraints.push(SparseRow::weighted(row));
        }
    };
    equation(&[(5, 1), (6, 1), (7, 1), (4, -1)], 16, 2);
    equation(&[(2, 1), (5, 1), (6, 4), (7, 10), (0, -1)], 8, 4);
    equation(&[(1, 1), (5, 1), (6, 4), (7, 10), (3, -1)], 8, 4);
    assert_eq!(base, WIDTH);
    t
}

// The APP trailer pins exactly two rows. A one-step leaf consists of
// an identity row and a nonempty payment row. No dummy transaction.
fn witness(rows: [Summary; 2], children: [Digest; 2], image: Digest) -> Witness {
    let public = rows
        .iter()
        .flat_map(|r| r.span.words())
        .flat_map(u64::to_le_bytes)
        .collect();
    let mut w = Witness::new(NAME, &[children[0], children[1], image].concat());
    w.output_table(payment_table(), 2, Some(public), 1, move |i, r| {
        rows[i].write(r)
    });
    w
}

/// The caller pins the profile and the relation. A proof cannot supply either.
pub struct StepCircuit {
    pub(super) vk: VerifierKey,
    pub(super) profile: TerminalProfile,
}

impl StepCircuit {
    pub fn new(profile: TerminalProfile) -> Result<Self> {
        if !matches!(
            profile,
            TerminalProfile::CompactZk | TerminalProfile::ZeroAbortZk
        ) {
            return Err("payment accumulators support compact or zero-abort".into());
        }
        let mut srel = Witness::new(NAME, &[]).srel;
        srel.tables.push(payment_table());
        Ok(Self {
            vk: VerifierKey::from_srel(srel),
            profile,
        })
    }
    pub fn relation(&self) -> &SrelBundle {
        &self.vk.srel
    }

    fn prove(
        &self,
        engine: &dyn FusedTableEngine,
        rows: [Summary; 2],
        children: [Digest; 2],
        history: Option<PrivateOpening>,
    ) -> Result<LatticeAccumulator> {
        let summary = rows[0].join(rows[1])?;
        let w = witness(
            rows,
            children,
            history.as_ref().map_or(NONE, PrivateOpening::digest),
        );
        let proof = try_prove_pair(
            engine,
            &self.vk,
            &w.statement,
            w.streams()[0],
            PrivacyMode::ZkConstantTime,
            self.profile,
        )
        .map_err(|e| format!("payment fold failed ({e:?})"))?;
        let receipt = PaymentReceipt {
            statement: w.statement,
            proof,
        };
        Ok(LatticeAccumulator {
            summary,
            receipt,
            history,
        })
    }

    pub fn leaf(
        &self,
        engine: &dyn FusedTableEngine,
        start: State,
        amount: u64,
    ) -> Result<LatticeAccumulator> {
        self.prove(
            engine,
            [Summary::empty(start), Summary::payment(start, amount)?],
            [NONE; 2],
            None,
        )
    }

    pub fn advance(
        &self,
        engine: &dyn FusedTableEngine,
        previous: &LatticeAccumulator,
        amount: u64,
    ) -> Result<LatticeAccumulator> {
        let next = Summary::payment(previous.summary.span.end, amount)?;
        let (id, history) = self.consume(previous)?;
        self.prove(engine, [previous.summary, next], [id, NONE], Some(history))
    }

    pub fn merge(
        &self,
        engine: &dyn FusedTableEngine,
        left: &LatticeAccumulator,
        right: &LatticeAccumulator,
    ) -> Result<LatticeAccumulator> {
        let (l, a) = self.consume(left)?;
        let (r, b) = self.consume(right)?;
        let history = fold::reset(self, Some(&a), &b, [l, r])?;
        self.prove(engine, [left.summary, right.summary], [l, r], Some(history))
    }

    /// Build an ordered binary scan, including non-power-of-two lengths.
    /// Each worker holds only the two summaries being merged at this node.
    pub fn scan_tree(
        &self,
        engine: &dyn FusedTableEngine,
        mut start: State,
        payments: &[u64],
    ) -> Result<LatticeAccumulator> {
        let mut leaves = Vec::with_capacity(payments.len());
        for &amount in payments {
            leaves.push((start, amount));
            start = start.pay(amount)?;
        }
        self.scan(engine, &leaves)
    }

    fn scan(
        &self,
        engine: &dyn FusedTableEngine,
        leaves: &[(State, u64)],
    ) -> Result<LatticeAccumulator> {
        match leaves {
            [] => Err("empty scan".into()),
            &[(start, amount)] => self.leaf(engine, start, amount),
            _ => {
                let (a, b) = leaves.split_at(leaves.len() / 2);
                let (left, right) = rayon::join(|| self.scan(engine, a), || self.scan(engine, b));
                self.merge(engine, &left?, &right?)
            }
        }
    }

    /// Check the private opening against the digest in this node's
    /// statement. The first leaf has no deferred children.
    pub fn check_history(&self, child: &LatticeAccumulator) -> Result<Option<ResetNorm>> {
        let (_, _, image) = child
            .receipt
            .boundaries()
            .ok_or("invalid payment statement")?;
        match &child.history {
            None if image == NONE => Ok(None),
            Some(w) if w.digest() == image => w.decide(self).map(Some),
            _ => Err("wrong history image".into()),
        }
    }

    fn consume(&self, child: &LatticeAccumulator) -> Result<(Digest, PrivateOpening)> {
        let span = child.summary.span;
        let checked = self
            .opening(span.start, span.end, span.steps, &child.receipt)
            .ok_or("invalid prior payment receipt")?;
        self.check_history(child)?;
        let id = child.receipt.id(&checked);
        Ok((id, fold::roll(self, child.history.as_ref(), id, checked)?))
    }

    /// Also authenticate the specific child receipt(s) when supplied.
    /// For an extension, the right row must be a single fresh payment.
    pub fn verify_children(
        &self,
        parent: &PaymentReceipt,
        left: &PaymentReceipt,
        right: Option<&PaymentReceipt>,
    ) -> bool {
        let Some(([a, b], ids, _)) = parent.boundaries() else {
            return false;
        };
        let Some(n) = a.steps.checked_add(b.steps) else {
            return false;
        };
        let Some(l) = self.opening(a.start, a.end, a.steps, left) else {
            return false;
        };
        let right_id = match right {
            Some(r) => {
                let Some(open) = self.opening(b.start, b.end, b.steps, r) else {
                    return false;
                };
                r.id(&open)
            }
            None if b.steps == 1 => NONE,
            None => return false,
        };
        ids == [left.id(&l), right_id] && verify_payment_tip(self, &a.start, &b.end, n, parent)
    }

    /// Verify before returning the image digest or measured response norm.
    pub fn opening(
        &self,
        start: State,
        end: State,
        steps: u64,
        tip: &PaymentReceipt,
    ) -> Option<OpeningSummary> {
        let mut summary = OpeningSummary::default();
        tip.check(
            &self.vk,
            self.profile,
            start,
            end,
            steps,
            Some(&mut summary),
        )?;
        Some(summary)
    }
}

/// Prover-side state. Only the receipt crosses the verifier boundary.
/// The counts are the reusable short witness, not part of the wire format.
pub struct LatticeAccumulator {
    summary: Summary,
    receipt: PaymentReceipt,
    pub(super) history: Option<PrivateOpening>,
}

impl LatticeAccumulator {
    pub fn tip(&self) -> &PaymentReceipt {
        &self.receipt
    }
    pub fn start(&self) -> State {
        self.summary.span.start
    }
    pub fn end(&self) -> State {
        self.summary.span.end
    }
    pub fn steps(&self) -> u64 {
        self.summary.span.steps
    }
}

/// Standalone reachability from the independent boundary and exact count.
pub fn verify_payment_tip(
    vk_step: &StepCircuit,
    s0: &State,
    st: &State,
    steps: u64,
    tip: &PaymentReceipt,
) -> bool {
    tip.check(&vk_step.vk, vk_step.profile, *s0, *st, steps, None)
        .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_core::{codec, field::*, SpliffProof};
    use spliff_cpu::CpuEngine;
    use spliff_verify::{relation, sumcheck, terminal};
    use wire::STATEMENT_BYTES;

    const START: State = State {
        debit: 100_000,
        credit: 255,
    };
    const COMPACT: TerminalProfile = TerminalProfile::CompactZk;

    #[test]
    fn tampered_prev_step_rejected() -> Result<()> {
        let cpu = CpuEngine::new();
        let circuit = StepCircuit::new(COMPACT)?;
        let mut prev = circuit.leaf(&cpu, START, 4)?;
        let same = circuit.leaf(&cpu, START, 4)?;
        let current = circuit.advance(&cpu, &prev, 10)?;
        assert!(circuit.verify_children(current.tip(), prev.tip(), None));
        assert!(!circuit.verify_children(current.tip(), same.tip(), None));
        let mut changed = current.tip().clone();
        changed.statement[STATEMENT_BYTES - 72] ^= 1;
        assert!(!verify_payment_tip(
            &circuit,
            &START,
            &current.end(),
            2,
            &changed
        ));
        prev.receipt.proof[80] ^= 1;
        assert!(circuit.advance(&cpu, &prev, 1).is_err());
        assert!(!circuit.verify_children(current.tip(), prev.tip(), None));
        Ok(())
    }

    #[test]
    fn tampered_accumulator_rejected() -> Result<()> {
        let cpu = CpuEngine::new();
        let circuit = StepCircuit::new(COMPACT)?;
        let acc = circuit.leaf(&cpu, START, 10)?;
        let tip = acc.tip();
        let original = SpliffProof::from_bytes(tip.proof()).unwrap();
        assert_eq!(original.columns, 1);
        for change in 0..8 {
            let mut p = original.clone();
            match change {
                0 => p.root_commitment[0][0] ^= 1,
                1 => p.root_commitment[COMPACT.rank() - 1][1] ^= 1,
                2 => p.cascade_commitments.push([0; 64]),
                3 => p.linear_tie_rings[0][3] ^= 1,
                4 => p.sumcheck_rounds[0].0 .0[0] ^= 1,
                5 => p.schnorr_digest[2] ^= 1,
                6 => p.rice_response[32] ^= 1,
                _ => p.rice_response[500] ^= 1,
            }
            let mut bad = tip.clone();
            bad.proof = p.to_bytes();
            assert!(
                !verify_payment_tip(&circuit, &START, &acc.end(), 1, &bad),
                "field {change}"
            );
        }
        let mut frame = tip.to_bytes();
        assert!(PaymentReceipt::from_bytes(&frame[1..]).is_none());
        frame[TIP_BYTES - 1] = 1;
        assert!(PaymentReceipt::from_bytes(&frame).is_none());
        frame[STATEMENT_BYTES..STATEMENT_BYTES + 4].fill(255);
        assert!(PaymentReceipt::from_bytes(&frame).is_none());
        Ok(())
    }

    #[test]
    fn tampered_state_transition_rejected() -> Result<()> {
        let cpu = CpuEngine::new();
        let circuit = StepCircuit::new(COMPACT)?;
        let acc = circuit.leaf(&cpu, START, 4)?;
        let wrong = START.pay(1)?;
        assert!(!verify_payment_tip(&circuit, &START, &wrong, 1, acc.tip()));
        assert!(!verify_payment_tip(
            &circuit,
            &wrong,
            &acc.end(),
            1,
            acc.tip()
        ));
        assert!(!verify_payment_tip(
            &circuit,
            &START,
            &acc.end(),
            2,
            acc.tip()
        ));
        assert!(!verify_payment_tip(
            &StepCircuit::new(TerminalProfile::ZeroAbortZk)?,
            &START,
            &acc.end(),
            1,
            acc.tip()
        ));
        assert!(circuit.leaf(&cpu, START, 2).is_err());
        assert!(State {
            debit: 0,
            credit: 1
        }
        .pay(1)
        .is_err());
        assert!(State {
            debit: 1,
            credit: u64::MAX
        }
        .pay(1)
        .is_err());
        // Bypass payment construction, so rejection has to come from the matrix.
        let mut invalid = acc.summary;
        invalid.span.end = wrong;
        let w = witness([Summary::empty(START), invalid], [NONE; 2], NONE);
        assert!(matches!(
            try_prove_pair(
                &cpu,
                &circuit.vk,
                &w.statement,
                w.streams()[0],
                PrivacyMode::ZkConstantTime,
                COMPACT
            ),
            Err(spliff_prover::ProveError::Sumcheck)
        ));
        Ok(())
    }

    #[test]
    fn multi_hop_chain_constant_size_and_norm_invariant() -> Result<()> {
        let cpu = CpuEngine::new();
        for profile in [COMPACT, TerminalProfile::ZeroAbortZk] {
            let circuit = StepCircuit::new(profile)?;
            let mut acc = circuit.leaf(&cpu, START, 1)?;
            let mut state = START.pay(1)?;
            let mut limit = None;
            let mut reset_limit = None;
            for n in 1..=16 {
                if n > 1 {
                    let amount = DENOM[(n - 1) as usize % 3];
                    state = state.pay(amount)?;
                    acc = circuit.advance(&cpu, &acc, amount)?;
                }
                let frame = acc.tip().to_bytes();
                if n > 1 {
                    let reset = circuit.check_history(&acc)?.unwrap();
                    assert_eq!(reset.bound_sq, *reset_limit.get_or_insert(reset.bound_sq));
                    assert!(
                        reset.norm_sq > 0
                            && reset.norm_sq <= reset.bound_sq
                            && reset.max_abs <= RESET_INF
                    );
                }
                assert_eq!(frame.len(), TIP_BYTES);
                let tip = PaymentReceipt::from_bytes(&frame).unwrap();
                let opened = circuit.opening(START, state, n, &tip).unwrap();
                assert_eq!(opened.bound_sq, *limit.get_or_insert(opened.bound_sq));
                assert!(opened.norm_sq > 0 && opened.norm_sq <= opened.bound_sq);
                assert!(opened.max_abs <= 17 << (profile.rice(1) + 2));
                assert!(circuit
                    .vk
                    .verify_with_profile(tip.statement(), tip.proof(), profile));
                check_image(&circuit.vk, &tip, opened);
            }
        }
        Ok(())
    }

    // Independently reconstruct [A I](z1, e), including the untransmitted
    // error. Compare with the digest computed from the expanded high part.
    fn check_image(vk: &VerifierKey, tip: &PaymentReceipt, stats: OpeningSummary) {
        let p = SpliffProof::from_bytes(tip.proof()).unwrap();
        let (sys, _) = relation::compile_packed(&vk.srel, &p.tables, tip.statement()).unwrap();
        let mut tr = terminal::begin(&p);
        let (linear, rhs) = sumcheck::linear(&sys, &mut tr, &p).unwrap();
        terminal::check_constants(&p.linear_tie_rings, rhs).unwrap();
        let root: Vec<_> = p.root_commitment.iter().map(codec::expand_root).collect();
        let (lift, rest) =
            codec::unpack_lift(p.profile, &p.schnorr_digest, &p.rice_response).unwrap();
        let rank = p.profile.rank();
        let k = p.profile.rice(1);
        let (hint, rice) = codec::split_hint(rest, rank).unwrap();
        let z = codec::rice_unpack(rice, linear[0].len() * 64, k, 12 << k, stats.bound_sq)
            .unwrap();
        let mut v: Vec<_> = z.chunks_exact(64).map(slots60).collect();
        let base = terminal::hint_base(vk, &v, &root, &slots60(&lift.map(i64::from))).unwrap();
        let mut high = base.clone();
        codec::use_hint(&mut high, hint, k + 2).unwrap();
        let errors: Vec<_> = high
            .iter()
            .flatten()
            .zip(base.iter().flatten())
            .map(|(&w, &a)| codec::centered(sub60(w << (k + 2), a)))
            .collect();
        let full = z.iter().chain(&errors);
        assert_eq!(
            stats.norm_sq,
            full.clone()
                .map(|&x| i128::from(x).pow(2) as u128)
                .sum::<u128>()
        );
        assert_eq!(stats.max_abs, full.map(|x| x.unsigned_abs()).max().unwrap());
        v.extend(errors.chunks_exact(64).map(slots60));
        let u = terminal::map(vk.terminal_key_slots.as_slice(), &v, rank).unwrap();
        let mut h = blake3::Hasher::new();
        for x in u.iter().flatten() {
            h.update(&x.to_le_bytes());
        }
        assert_eq!(stats.target_digest, *h.finalize().as_bytes());
    }

    #[test]
    fn independently_valid_rows_must_meet() -> Result<()> {
        let cpu = CpuEngine::new();
        let circuit = StepCircuit::new(COMPACT)?;
        let a = Summary::payment(START, 10)?;
        let b = Summary::payment(START, 4)?;
        let w = witness([a, b], [[1; 32], NONE], [2; 32]);
        let proof = try_prove_pair(
            &cpu,
            &circuit.vk,
            &w.statement,
            w.streams()[0],
            PrivacyMode::ZkConstantTime,
            COMPACT,
        )
        .map_err(|e| format!("{e:?}"))?;
        assert!(circuit.vk.verify(&w.statement, &proof));
        let tip = PaymentReceipt {
            statement: w.statement,
            proof,
        };
        assert!(!verify_payment_tip(&circuit, &START, &b.span.end, 2, &tip));
        assert!(PaymentReceipt::from_bytes(&tip.to_bytes()).is_none());
        Ok(())
    }

    #[test]
    fn uneven_scan_can_continue() -> Result<()> {
        let cpu = CpuEngine::new();
        let circuit = StepCircuit::new(COMPACT)?;
        assert!(circuit.scan_tree(&cpu, START, &[]).is_err());
        let payments = [10, 1, 4, 4, 1, 10, 1];
        let expected = payments.into_iter().try_fold(START, State::pay)?;
        let tree = circuit.scan_tree(&cpu, START, &payments)?;
        assert!(verify_payment_tip(
            &circuit,
            &START,
            &expected,
            7,
            tree.tip()
        ));
        let tip = circuit.advance(&cpu, &tree, 4)?;
        assert!(verify_payment_tip(
            &circuit,
            &START,
            &expected.pay(4)?,
            8,
            tip.tip()
        ));
        Ok(())
    }

    #[test]
    fn ordered_merge_and_full_width_carries() -> Result<()> {
        let cpu = CpuEngine::new();
        let circuit = StepCircuit::new(COMPACT)?;
        let left = circuit.leaf(&cpu, START, 10)?;
        let right = circuit.leaf(&cpu, left.end(), 4)?;
        let joined = circuit.merge(&cpu, &left, &right)?;
        assert!(circuit.verify_children(joined.tip(), left.tip(), Some(right.tip())));
        assert!(!circuit.verify_children(joined.tip(), right.tip(), Some(left.tip())));
        assert!(!circuit.verify_children(joined.tip(), left.tip(), None));
        assert!(circuit.merge(&cpu, &right, &left).is_err());
        let big = Summary {
            span: Segment {
                start: State {
                    debit: u64::MAX,
                    credit: 0,
                },
                end: State {
                    debit: 0,
                    credit: u64::MAX,
                },
                steps: u64::MAX,
            },
            counts: [u64::MAX, 0, 0],
        };
        let w = witness([big, left.summary], [NONE; 2], NONE);
        let t = &w.srel.tables[0];
        let mut row = crate::tests::check_row(&w, 0, 0);
        for i in 2..row.len() {
            row[i] ^= true;
            assert!(!t.check_assignment(&row), "wire {i}");
            row[i] ^= true;
        }
        Ok(())
    }
}
