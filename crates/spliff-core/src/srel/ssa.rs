//! Bit-vector SSA for integer relations.
//!
//! Build expressions independently of the table, then lower all observed
//! bits together. Handles belong to one DAG. Only external inputs and the
//! result of [`SsaDag::lower_into`] refer to physical table columns.
//! Words are little endian. Slices, rotations and extensions are wiring.

use super::{BitSliceOp, SparseRow, TableSpec};
use alloc::{sync::Arc, vec, vec::Vec};
use core::array::from_fn;

#[cfg(not(feature = "std"))]
use alloc::collections::BTreeMap as Map;
#[cfg(feature = "std")]
use std::collections::HashMap as Map;

/// Zero and one are literals. All other handles are local to a builder.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct SsaBit(pub u32);

impl SsaBit {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    fn index(self) -> usize {
        self.0 as usize
    }
}

pub type SsaWord<const N: usize = 64> = [SsaBit; N];

use SsaBit as Bit;
const ZERO: Bit = Bit::ZERO;
const ONE: Bit = Bit::ONE;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
enum Node {
    External(u32),
    Not(Bit),
    And(Bit, Bit),
    Or(Bit, Bit),
    Xor(Bit, Bit),
    Mux(Bit, Bit, Bit),
    Sum(u32),
}

struct Sum {
    a: Arc<[Bit]>,
    b: Arc<[Bit]>,
    sub: bool,
    // Only [lo, width) and the final carry need handles.
    lo: usize,
    base: usize,
}

impl Sum {
    fn bit(&self, i: usize) -> Bit {
        if i >= self.lo {
            Bit((self.base + (i - self.lo)) as u32)
        } else {
            self.a[i].max(self.b[i])
        }
    }

    fn carry(&self) -> Bit {
        self.bit(self.a.len())
    }
}

/// Structural interning never depends on map iteration order.
pub struct SsaDag {
    nodes: Vec<Node>,
    gates: Map<Node, Bit>,
    words: Map<Arc<[Bit]>, usize>,
    sums: Vec<Sum>,
    arithmetic: Map<(usize, usize, bool), usize>,
}

impl Default for SsaDag {
    fn default() -> Self {
        Self {
            nodes: vec![Node::External(0), Node::External(1)],
            gates: Map::new(),
            words: Map::new(),
            sums: Vec::new(),
            arithmetic: Map::new(),
        }
    }
}

impl SsaDag {
    pub fn new() -> Self {
        Self::default()
    }

    fn node(&self, bit: Bit) -> Node {
        self.nodes[bit.index()]
    }

    fn intern(&mut self, node: Node) -> Bit {
        *self.gates.entry(node).or_insert_with(|| {
            let id = Bit(self.nodes.len().try_into().expect("SSA handle limit"));
            self.nodes.push(node);
            id
        })
    }

    /// Use an initialized table wire, or a port ID for [Self::lower_with_inputs].
    pub fn external(&mut self, wire: u32) -> SsaBit {
        if wire < 2 {
            Bit(wire)
        } else {
            self.intern(Node::External(wire))
        }
    }

    pub fn external_word<const N: usize>(&mut self, wires: [u32; N]) -> SsaWord<N> {
        wires.map(|w| self.external(w))
    }

    pub fn constant<const N: usize>(value: u64) -> SsaWord<N> {
        from_fn(|i| Bit(u32::from(i < 64 && value >> i & 1 != 0)))
    }

    pub fn not(&mut self, a: SsaBit) -> SsaBit {
        match self.node(a) {
            Node::External(x @ 0..=1) => Bit(1 - x),
            Node::Not(x) => x,
            _ => self.intern(Node::Not(a)),
        }
    }

    pub fn and(&mut self, a: SsaBit, b: SsaBit) -> SsaBit {
        let (a, b) = (a.min(b), a.max(b));
        if a == ZERO || self.node(b) == Node::Not(a) {
            ZERO
        } else if a == ONE || a == b {
            b
        } else {
            self.intern(Node::And(a, b))
        }
    }

    pub fn or(&mut self, a: SsaBit, b: SsaBit) -> SsaBit {
        let (a, b) = (a.min(b), a.max(b));
        if a == ONE || self.node(b) == Node::Not(a) {
            ONE
        } else if a == ZERO || a == b {
            b
        } else {
            self.intern(Node::Or(a, b))
        }
    }

    pub fn xor(&mut self, a: SsaBit, b: SsaBit) -> SsaBit {
        let (a, b) = (a.min(b), a.max(b));
        if a == b {
            ZERO
        } else if a == ZERO {
            b
        } else if a == ONE {
            self.not(b)
        } else if self.node(b) == Node::Not(a) {
            ONE
        } else {
            self.intern(Node::Xor(a, b))
        }
    }

    pub fn mux(&mut self, c: SsaBit, t: SsaBit, f: SsaBit) -> SsaBit {
        if c == ONE || t == f {
            return t;
        }
        if c == ZERO {
            return f;
        }
        if f == ZERO || f == c {
            return self.and(c, t);
        }
        if t == ONE || t == c {
            return self.or(c, f);
        }
        if t == ZERO || f == ONE {
            let n = self.not(c);
            return if t == ZERO {
                self.and(n, f)
            } else {
                self.or(n, t)
            };
        }
        if let Node::Not(x) = self.node(c) {
            return self.mux(x, f, t);
        }
        self.intern(Node::Mux(c, t, f))
    }

    pub fn not_word<const N: usize>(&mut self, a: SsaWord<N>) -> SsaWord<N> {
        a.map(|x| self.not(x))
    }

    pub fn and_word<const N: usize>(&mut self, a: SsaWord<N>, b: SsaWord<N>) -> SsaWord<N> {
        from_fn(|i| self.and(a[i], b[i]))
    }

    pub fn or_word<const N: usize>(&mut self, a: SsaWord<N>, b: SsaWord<N>) -> SsaWord<N> {
        from_fn(|i| self.or(a[i], b[i]))
    }

    pub fn xor_word<const N: usize>(&mut self, a: SsaWord<N>, b: SsaWord<N>) -> SsaWord<N> {
        from_fn(|i| self.xor(a[i], b[i]))
    }

    pub fn mux_word<const N: usize>(
        &mut self,
        c: SsaBit,
        t: SsaWord<N>,
        f: SsaWord<N>,
    ) -> SsaWord<N> {
        from_fn(|i| self.mux(c, t[i], f[i]))
    }

    pub fn slli<const N: usize>(&self, x: SsaWord<N>, shift: usize) -> SsaWord<N> {
        from_fn(|i| if i < shift { ZERO } else { x[i - shift] })
    }

    pub fn srli<const N: usize>(&self, x: SsaWord<N>, shift: usize) -> SsaWord<N> {
        from_fn(|i| if shift < N - i { x[i + shift] } else { ZERO })
    }

    fn word(&mut self, x: &[Bit]) -> (usize, Arc<[Bit]>) {
        if let Some((xs, &i)) = self.words.get_key_value(x) {
            return (i, xs.clone());
        }
        let i = self.words.len();
        let xs: Arc<[Bit]> = x.into();
        self.words.insert(xs.clone(), i);
        (i, xs)
    }

    // The second output is carry for addition and no-borrow for subtraction.
    fn arithmetic<const N: usize>(
        &mut self,
        mut a: SsaWord<N>,
        mut b: SsaWord<N>,
        sub: bool,
    ) -> (SsaWord<N>, Bit) {
        let mut lo = 0;
        while lo < N {
            if sub && a[lo] == b[lo] {
                // Do not bring cancelled inputs back to life when this
                // difference is later absorbed into a wider active window.
                a[lo] = ZERO;
                b[lo] = ZERO;
            } else if b[lo] != ZERO && (sub || a[lo] != ZERO) {
                break;
            }
            lo += 1;
        }
        if lo == N {
            let result = from_fn(|i| a[i].max(b[i]));
            return (result, Bit(sub as u32));
        }
        if a.iter().chain(&b).all(|&x| x <= ONE) {
            let mut c = sub as u32;
            let result = from_fn(|i| {
                let s = a[i].0 + (b[i].0 ^ sub as u32) + c;
                c = s >> 1;
                Bit(s & 1)
            });
            return (result, Bit(c));
        }
        let (ai, a) = self.word(&a);
        let (bi, b) = self.word(&b);
        let key = if !sub && bi < ai {
            (bi, ai, sub)
        } else {
            (ai, bi, sub)
        };
        let id = *self.arithmetic.entry(key).or_insert_with(|| {
            let base = self.nodes.len();
            let id = self.sums.len();
            let end = base.checked_add(N - lo + 1).expect("SSA handle limit");
            assert!(end <= u32::MAX as usize, "SSA handle limit");
            self.nodes.resize(end, Node::Sum(id as u32));
            self.sums.push(Sum {
                a,
                b,
                sub,
                lo,
                base,
            });
            id
        });
        let s = &self.sums[id];
        (from_fn(|i| s.bit(i)), s.carry())
    }

    pub fn add<const N: usize>(&mut self, a: SsaWord<N>, b: SsaWord<N>) -> SsaWord<N> {
        self.arithmetic(a, b, false).0
    }

    pub fn sub<const N: usize>(&mut self, a: SsaWord<N>, b: SsaWord<N>) -> SsaWord<N> {
        self.arithmetic(a, b, true).0
    }

    pub fn add_with_carry<const N: usize>(
        &mut self,
        a: SsaWord<N>,
        b: SsaWord<N>,
    ) -> (SsaWord<N>, SsaBit) {
        self.arithmetic(a, b, false)
    }

    /// The borrow is one exactly when unsigned a < b.
    pub fn sub_with_borrow<const N: usize>(
        &mut self,
        a: SsaWord<N>,
        b: SsaWord<N>,
    ) -> (SsaWord<N>, SsaBit) {
        let (z, ge) = self.arithmetic(a, b, true);
        (z, self.not(ge))
    }

    /// Return equalities equivalent to requiring all the given bits to vanish.
    /// Their endpoints can be batched with other roots before lowering.
    pub fn require_zero(&self, bits: &[SsaBit]) -> Vec<(SsaBit, SsaBit)> {
        let mut pending = vec![false; self.nodes.len()];
        for x in bits {
            pending[x.index()] = true;
        }
        let mut pairs = Vec::new();
        for i in (1..pending.len()).rev() {
            if !pending[i] {
                continue;
            }
            match self.nodes[i] {
                Node::Or(a, b) => {
                    pending[a.index()] = true;
                    pending[b.index()] = true;
                }
                Node::Xor(a, b) => pairs.push((a, b)),
                Node::Not(a) => pairs.push((a, ONE)),
                _ => pairs.push((Bit(i as u32), ZERO)),
            }
        }
        pairs
    }

    // A sum is one operation even if many projections are observed. Visit
    // it once, after all those uses are known, including a possible carry.
    fn backwards<'a>(
        &'a self,
        roots: &[Bit],
        fusion: Option<&[usize]>,
        plan: &mut Vec<Step<'a>>,
    ) -> Vec<usize> {
        let mut uses = vec![0usize; self.nodes.len()];
        for x in roots {
            uses[x.index()] += 1;
        }
        for i in (2..self.nodes.len()).rev() {
            let dst = Bit(i as u32);
            let node = self.nodes[i];
            if let Node::Sum(id) = node {
                let s = &self.sums[id as usize];
                if i != s.base {
                    continue;
                }
                let carry = s.carry().index();
                let Some(last) = uses[i..=carry].iter().rposition(|&u| u != 0) else {
                    continue;
                };
                let end = (s.lo + last + 1).min(s.a.len());
                let mut visit = |x: &[Bit]| {
                    for b in &x[s.lo..end] {
                        uses[b.index()] += 1;
                    }
                };
                if let Some(counts) = fusion {
                    // Even if only the parent's carry is observed, reassociating
                    // would count overflow discarded by its children.
                    let mut terms = vec![(&s.a[..], false), (&s.b[..], s.sub)];
                    if counts[carry] == 0 {
                        let mut j = 0;
                        while j < terms.len() && terms.len() < 16 {
                            let (xs, negative) = terms[j];
                            if let Some(child) = self.absorb(xs, s.lo, end, counts) {
                                terms[j] = (&child.a, negative);
                                terms.push((&child.b, negative ^ child.sub));
                            } else {
                                j += 1;
                            }
                        }
                    }
                    for &(x, _) in &terms {
                        visit(x);
                    }
                    plan.push(Step::Add(s, end, terms));
                } else {
                    visit(&s.a);
                    visit(&s.b);
                }
                continue;
            }
            if uses[i] == 0 {
                continue;
            }
            if let Some(counts) = fusion {
                if matches!(node, Node::Xor(..) | Node::Not(_)) {
                    let (xs, invert) = self.parity(dst, counts);
                    for x in &xs {
                        uses[x.index()] += 1;
                    }
                    plan.push(Step::Parity(dst, xs, invert));
                    continue;
                }
                plan.push(Step::Gate(dst, node));
            }
            match node {
                Node::External(_) => (),
                Node::Not(a) => uses[a.index()] += 1,
                Node::And(a, b) | Node::Or(a, b) | Node::Xor(a, b) => {
                    uses[a.index()] += 1;
                    uses[b.index()] += 1;
                }
                Node::Mux(c, t, f) => {
                    uses[c.index()] += 1;
                    uses[t.index()] += 1;
                    uses[f.index()] += 1;
                }
                Node::Sum(_) => unreachable!(),
            }
        }
        uses
    }

    // Match the complete prefix, including any low aliases. Shifted, mixed
    // or zero-extended projections must retain their own modular boundary.
    fn absorb(&self, xs: &[Bit], lo: usize, end: usize, uses: &[usize]) -> Option<&Sum> {
        let Node::Sum(id) = self.node(xs[end - 1]) else {
            return None;
        };
        let s = &self.sums[id as usize];
        if s.lo < lo
            || s.lo >= end
            || end > s.a.len()
            || (lo..end).any(|j| xs[j] != s.bit(j))
            || (s.lo..end).any(|j| uses[s.bit(j).index()] != 1)
            || uses[s.bit(end).index()..=s.carry().index()]
                .iter()
                .any(|&n| n != 0)
        {
            return None;
        }
        Some(s)
    }

    fn parity(&self, dst: Bit, uses: &[usize]) -> (Vec<Bit>, bool) {
        let mut leaves = vec![dst];
        let mut invert = false;
        let mut i = 0;
        while i < leaves.len() {
            let x = leaves[i];
            if x == dst || uses[x.index()] == 1 {
                match self.node(x) {
                    Node::Xor(a, b) if leaves.len() < 31 => {
                        leaves[i] = a;
                        leaves.push(b);
                        continue;
                    }
                    Node::Not(a) => {
                        leaves[i] = a;
                        invert = !invert;
                        continue;
                    }
                    _ => {}
                }
            }
            i += 1;
        }
        leaves.sort_unstable();
        let mut n = 0;
        for i in 0..leaves.len() {
            if n > 0 && leaves[n - 1] == leaves[i] {
                n -= 1;
            } else {
                leaves[n] = leaves[i];
                n += 1;
            }
        }
        leaves.truncate(n);
        (leaves, invert)
    }

    fn plan(&self, roots: &[Bit]) -> Vec<Step<'_>> {
        let counts = self.backwards(roots, None, &mut Vec::new());
        let mut plan = Vec::new();
        // Walk again using the fused inputs. Cancellation can make entire
        // cones dead, including bits of a previously live summand.
        self.backwards(roots, Some(&counts), &mut plan);
        plan
    }

    /// External identifiers surviving fusion, in creation order, without literals.
    pub fn live_inputs(&self, roots: &[SsaBit]) -> Vec<u32> {
        self.plan(roots)
            .iter()
            .rev()
            .filter_map(Step::input)
            .map(|(_, id)| id)
            .collect()
    }

    /// Append the live cone to an initialized table. Duplicate roots and
    /// aliases preserve order. Batch related outputs to share their cones.
    pub fn lower_into(&self, t: &mut TableSpec, roots: &[SsaBit]) -> Vec<u32> {
        self.lower_with_inputs(t, roots, |_, id| id)
    }

    /// Resolve each live external identifier once before emitting any gates.
    /// The callback may allocate an input or return an existing physical wire.
    /// Identifiers zero and one are literals and never reach the callback.
    pub fn lower_with_inputs(
        &self,
        t: &mut TableSpec,
        roots: &[SsaBit],
        mut resolve: impl FnMut(&mut TableSpec, u32) -> u32,
    ) -> Vec<u32> {
        let plan = self.plan(roots);
        let mut wire = vec![u32::MAX; self.nodes.len()];
        wire[0] = 0;
        wire[1] = 1;
        for (dst, id) in plan.iter().rev().filter_map(Step::input) {
            let w = resolve(t, id);
            assert!(w < t.num_wires, "external wire outside input table");
            wire[dst.index()] = w;
        }
        for step in plan.into_iter().rev() {
            match step {
                Step::Gate(dst, node) => {
                    let get = |b: Bit| wire[b.index()];
                    wire[dst.index()] = match node {
                        Node::External(_) => continue,
                        Node::And(a, b) | Node::Or(a, b) => {
                            let (a, b) = (get(a), get(b));
                            let dst = reserve(t, 1);
                            if matches!(node, Node::And(..)) {
                                t.forward_schedule.push(BitSliceOp::And { dst, a, b });
                                t.constraints.push(SparseRow::product(vec![(dst, 1)], a, b));
                            } else {
                                t.forward_schedule
                                    .push(BitSliceOp::Maj3 { dst, a, b, c: 1 });
                                t.constraints.push(SparseRow::product(
                                    vec![(a, 1), (b, 1), (dst, -1)],
                                    a,
                                    b,
                                ));
                            }
                            dst
                        }
                        Node::Mux(c, yes, no) => {
                            let (c, a, b) = (get(c), get(yes), get(no));
                            let ca = reserve(t, 2);
                            let dst = ca + 1;
                            t.forward_schedule.push(BitSliceOp::And {
                                dst: ca,
                                a: c,
                                b: a,
                            });
                            t.forward_schedule.push(BitSliceOp::Xor { dst, a: c, b });
                            t.forward_schedule
                                .push(BitSliceOp::Maj3 { dst, a, b, c: dst });
                            t.constraints.push(SparseRow::product(vec![(ca, 1)], c, a));
                            t.constraints.push(SparseRow::product(
                                vec![(ca, 1), (b, 1), (dst, -1)],
                                c,
                                b,
                            ));
                            dst
                        }
                        _ => unreachable!(),
                    };
                }
                Step::Parity(dst, xs, invert) => {
                    let inputs = xs.iter().map(|b| wire[b.index()]).collect();
                    wire[dst.index()] = emit_parity(t, inputs, invert);
                }
                Step::Add(s, end, terms) => {
                    emit_add(t, &mut wire, s, end, &terms);
                }
            }
        }
        // A frontend may batch many cones into the same table. Avoid a
        // whole-table rescan on every append in optimized builds.
        debug_assert!(t.check_schedule() && t.lower_popcounts().is_some());
        roots.iter().map(|b| wire[b.index()]).collect()
    }
}

type Operand<'a> = (&'a [Bit], bool);

enum Step<'a> {
    Gate(Bit, Node),
    Parity(Bit, Vec<Bit>, bool),
    Add(&'a Sum, usize, Vec<Operand<'a>>),
}

impl Step<'_> {
    fn input(&self) -> Option<(Bit, u32)> {
        match *self {
            Step::Gate(dst, Node::External(id)) => Some((dst, id)),
            _ => None,
        }
    }
}

fn reserve(t: &mut TableSpec, n: usize) -> u32 {
    let base = t.num_wires;
    t.num_wires = base
        .checked_add(n.try_into().unwrap())
        .expect("table wire limit");
    base
}

fn emit_parity(t: &mut TableSpec, inputs: Vec<u32>, invert: bool) -> u32 {
    match inputs.as_slice() {
        [] => return u32::from(invert),
        &[x] => {
            if !invert {
                return x;
            }
            let dst = reserve(t, 1);
            t.forward_schedule.push(BitSliceOp::Not { dst, a: x });
            t.constraints
                .push(SparseRow::linear(vec![(x, 1), (dst, 1), (1, -1)]));
            return dst;
        }
        _ => {}
    }
    let width = inputs.len().ilog2() as usize + 1;
    let dst = reserve(t, width);
    let mut row = Vec::with_capacity(inputs.len() + width + 1);
    row.extend(inputs.iter().map(|&x| (x, 1)));
    if invert {
        row.extend([(dst, 1), (1, -1)]);
    } else {
        row.push((dst, -1));
    }
    row.extend((1..width).map(|j| (dst + j as u32, -(1i8 << j))));
    t.constraints.push(SparseRow::linear(row));
    emit_count(t, dst, &inputs, &inputs, false);
    if invert {
        t.forward_schedule.push(BitSliceOp::Not { dst, a: dst });
    }
    dst
}

/// Capture all inputs before reusing their slots. The codec reserves four
/// planes for small PopCounts, so use the two SkipAdd ports below eight.
/// At widths 4..7 the separate parity list omits paired carry inputs and
/// reads the original operands, since SkipAdd may overwrite complements.
fn emit_count(t: &mut TableSpec, dst: u32, xs: &[u32], parity: &[u32], invert: bool) {
    use BitSliceOp::*;
    match xs.len() {
        2..=3 => {
            let (a, b, c) = (xs[0], xs[1], xs.get(2).copied().unwrap_or(0));
            t.forward_schedule.push(SkipAdd {
                dst_lo: dst,
                dst_hi: dst + 1,
                inputs: [a, a, b, b, c, c, 0],
            });
        }
        4..=7 => {
            let mut inputs = [0; 7];
            inputs[..xs.len()].copy_from_slice(xs);
            t.forward_schedule.push(SkipAdd {
                dst_lo: dst + 1,
                dst_hi: dst + 2,
                inputs,
            });
            let mut a = parity[0];
            for &b in &parity[1..] {
                t.forward_schedule.push(Xor { dst, a, b });
                a = dst;
            }
            if invert {
                t.forward_schedule.push(Not { dst, a: dst });
            }
        }
        8..=31 => t.forward_schedule.push(PopCount {
            dst,
            inputs: xs.to_vec(),
        }),
        _ => unreachable!(),
    }
}

// The largest column has 16 inputs and 1+2+4+8 copies of the carry planes.
// The L1 bound counts *both* sides, including expanded complement constants.
const _: () =
    assert!((2 * 16 + 1 + 16) * (1u128 << 32) * 127 * 1024 < (crate::field::P60 / 2) as u128);

/// Add one complemented bit to an existing count, using a single plane
/// for both the complement and the propagating carry.
fn increment_complement(t: &mut TableSpec, dst: u32, top: u32, tmp: u32, x: u32) {
    t.forward_schedule.push(BitSliceOp::Not { dst: tmp, a: x });
    for a in dst..top {
        t.forward_schedule.push(BitSliceOp::SkipAdd {
            dst_lo: a,
            dst_hi: tmp,
            inputs: [a, a, tmp, tmp, 0, 0, 0],
        });
    }
    t.forward_schedule.push(BitSliceOp::Xor {
        dst: top,
        a: top,
        b: tmp,
    });
}

fn emit_add(t: &mut TableSpec, wire: &mut [u32], s: &Sum, end: usize, terms: &[Operand<'_>]) {
    let k = terms.len();
    let m = (k - 1).ilog2() as usize + 1;
    // With one active bit, negation is the identity modulo two.
    // Only binary nodes can have a separately observed carry.
    let signed = k == 2 || end - s.lo > 1;
    let negatives = terms.iter().filter(|x| signed && x.1).count();
    let first = t.num_wires;
    let mut restore_first = false;
    // A - B = A + !B + 1 modulo the active width. Each negative
    // summand contributes one to the initial carry, at most k-1 in all.
    let mut carry: [u32; 4] = from_fn(|i| ((negatives >> i) & 1) as u32);
    for start in (s.lo..end).step_by(32) {
        let width = (end - start).min(32);
        let base = reserve(t, width + m);
        let mut row = Vec::with_capacity((k + 2) * width + 2 * m);
        for (j, &x) in carry[..m].iter().enumerate() {
            if x != 0 {
                row.push((x, 1, j as u8));
            }
        }
        for j in 0..width {
            let dst = base + j as u32;
            let mut column = [0; 31];
            let mut parity = [0; 17];
            parity[0] = carry[0];
            let mut tmp = dst + m as u32;
            let mut deferred = [0; 16];
            let mut n = 0;
            for (l, &(xs, neg)) in terms.iter().enumerate() {
                let neg = signed && neg;
                let x = wire[xs[start + j].index()];
                parity[l + 1] = x;
                if x != 0 {
                    row.push((x, if neg { -1 } else { 1 }, j as u8));
                }
                column[l] = if neg {
                    if x <= 1 {
                        1 - x
                    } else if tmp == t.num_wires {
                        // The last few columns may run out of unused destinations.
                        // Leave this operand out of both count and parity for now.
                        deferred[n] = x;
                        n += 1;
                        parity[l + 1] = 0;
                        0
                    } else {
                        t.forward_schedule.push(BitSliceOp::Not { dst: tmp, a: x });
                        tmp += 1;
                        tmp - 1
                    }
                } else {
                    x
                };
            }
            if negatives != 0 {
                row.push((1, negatives as i8, j as u8));
            }
            // Binary carry bit h is worth 2^h unit inputs. The count
            // writes the sum and slides the carry one position to the
            // right, inside the output window itself.
            for (h, &x) in carry[..m].iter().enumerate() {
                column[k + (1 << h) - 1..k + (2 << h) - 1].fill(x);
            }
            emit_count(
                t,
                dst,
                &column[..k + (1 << m) - 1],
                &parity[..=k],
                (negatives - n) % 2 != 0,
            );
            if n != 0 {
                // Borrow the first result, whose parity is cheap to replay.
                // In the first column a later destination is still free.
                let scratch = if dst == first {
                    dst + m as u32 + 1
                } else {
                    restore_first = true;
                    first
                };
                for &x in &deferred[..n] {
                    increment_complement(t, dst, dst + m as u32, scratch, x);
                }
            }
            wire[s.bit(start + j).index()] = dst;
            row.push((dst, -1, j as u8));
            for (h, x) in carry[..m].iter_mut().enumerate() {
                *x = dst + 1 + h as u32;
            }
        }
        for (j, &x) in carry[..m].iter().enumerate() {
            row.push((x, -1, (width + j) as u8));
        }
        let equation = SparseRow::weighted(row);
        assert!(equation.folded_headroom_ok(1024));
        t.constraints.push(equation);
    }
    if restore_first {
        let mut a = wire[terms[0].0[s.lo].index()];
        for &(xs, _) in &terms[1..] {
            let b = wire[xs[s.lo].index()];
            t.forward_schedule
                .push(BitSliceOp::Xor { dst: first, a, b });
            a = first;
        }
    }
    if end == s.a.len() && k == 2 {
        wire[s.carry().index()] = carry[0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::srel::{RowKind, POPCOUNT_SCRATCH};

    fn table(n: usize) -> TableSpec {
        TableSpec {
            name: "ssa".into(),
            num_wires: 2 + n as u32,
            public_ties: n as u32,
            num_hints: 0,
            constraints: vec![],
            onehot_chunks: vec![],
            forward_schedule: vec![],
        }
    }

    fn inputs<const N: usize>(dag: &mut SsaDag, i: usize) -> SsaWord<N> {
        dag.external_word(from_fn(|j| 2 + (i * N + j) as u32))
    }

    fn bits(x: u64) -> [bool; 64] {
        from_fn(|i| x >> i & 1 != 0)
    }

    fn validate(t: &TableSpec, public: &[bool]) -> Vec<bool> {
        assert!(t.check_schedule());
        assert!(t
            .constraints
            .iter()
            .all(|r| r.folded_headroom_ok(1024) && r.wires_in_range(t.num_wires)));
        let row = t.checked_row(public, &[]).unwrap();
        let mut device = t.clone();
        device.forward_schedule = t.lower_popcounts().unwrap().into_owned();
        device.num_wires += POPCOUNT_SCRATCH as u32;
        assert!(device.check_schedule());
        assert_eq!(device.checked_row(public, &[]).unwrap()[..row.len()], row);
        row
    }

    fn check_flips(t: &TableSpec, row: &mut [bool], ids: impl IntoIterator<Item = u32>) {
        let public = row[2..2 + t.public_ties as usize].to_vec();
        for w in ids {
            let i = w as usize;
            row[i] ^= true;
            // An alias to a public input is fixed by its statement tie.
            assert!(
                row[2..2 + public.len()] != public || !t.check_assignment(row),
                "unconstrained wire {w}"
            );
            row[i] ^= true;
        }
    }

    #[test]
    fn lazy_ports_follow_cancellation_and_truncation() {
        let mut d = SsaDag::new();
        let dead = d.external(77);
        let a = d.external_word([99, 52, 22, 9]);
        let b = d.external_word([42, 78, 28, 11]);
        let sum = d.add(a, b);
        let temp = d.xor(dead, sum[1]);
        let y = d.xor(temp, dead);
        let roots = [y, y, ZERO, ONE, a[0]];
        let live = d.live_inputs(&roots);
        assert_eq!(live, [99, 52, 42, 78]);
        let mut ports = Vec::new();
        let mut t = table(0);
        let ids = d.lower_with_inputs(&mut t, &roots, |t, id| {
            assert!(t.forward_schedule.is_empty());
            ports.push(id);
            t.public_ties += 1;
            reserve(t, 1)
        });
        assert_eq!(ports, live);
        assert_eq!(ids, [7, 7, 0, 1, 2]);
        let row = validate(&t, &[true, false, true, false]);
        assert!(row[7]);
        let x = d.xor(a[0], b[0]);
        let root = d.or(x, a[1]);
        let pairs = d.require_zero(&[root, root, ZERO]);
        assert_eq!(pairs, [(a[0], b[0]), (a[1], ZERO)]);
        let diff = d.sub([dead, a[1]], [dead, b[1]]);
        let outer = d.sub(diff, [b[0], a[0]]);
        assert_eq!(d.live_inputs(&outer), live);
    }

    #[test]
    fn aliases_constants_and_dead_cones() {
        let mut d = SsaDag::new();
        let a: SsaWord = inputs(&mut d, 0);
        let b: SsaWord = inputs(&mut d, 1);
        let x = a[0];
        let y = b[0];
        let nx = d.not(x);
        assert_eq!(d.not(nx), x);
        assert_eq!(d.xor(x, ONE), nx);
        assert_eq!(d.xor(x, x), ZERO);
        assert_eq!(d.and(x, nx), ZERO);
        assert_eq!(d.or(x, nx), ONE);
        assert_eq!(d.and(x, y), d.and(y, x));
        assert_eq!(d.mux(x, y, y), y);
        assert_eq!(d.add(a, b), d.add(b, a));
        assert_eq!(d.sub(a, a), [ZERO; 64]);
        let l = d.slli(a, 32);
        let r = d.srli(b, 32);
        let z = d.add(l, r);
        assert_eq!(z, d.or_word(l, r));
        let mut t = table(128);
        let ws = d.lower_into(&mut t, &z);
        assert_eq!(ws, (98..130).chain(2..34).collect::<Vec<_>>());
        assert_eq!(t, table(128));
        let s = d.add(a, l);
        assert_eq!(&s[..32], &a[..32]);
        let roots = d.lower_into(&mut t, &[s[35], s[35]]);
        assert_eq!(roots, [133, 133]);
        assert_eq!(t.num_wires, 135);
        assert_eq!(t.constraints.len(), 1);
        validate(&t, &[true; 128]);
        for a in 0..16u32 {
            for b in 0..16u32 {
                let x = SsaDag::constant::<4>(a as u64);
                let y = SsaDag::constant::<4>(b as u64);
                assert_eq!(
                    d.add_with_carry(x, y),
                    (SsaDag::constant((a + b) as u64), Bit((a + b) >> 4))
                );
                assert_eq!(
                    d.sub_with_borrow(x, y),
                    (
                        SsaDag::constant(a.wrapping_sub(b) as u64),
                        Bit((a < b) as u32)
                    )
                );
            }
        }
    }

    #[test]
    fn exact_parity_width_and_boundary() {
        for k in 2..=65 {
            let mut d = SsaDag::new();
            let mut x = ZERO;
            for j in 0..k {
                let y = d.external(2 + j as u32);
                x = d.xor(x, y);
            }
            let mut t = table(k);
            let w = d.lower_into(&mut t, &[x])[0];
            if k <= 31 {
                assert_eq!(t.num_wires, 2 + k as u32 + 1 + k.ilog2());
                assert_eq!(t.constraints.len(), 1);
            }
            assert!(t.constraints.iter().all(SparseRow::is_linear));
            for count in 0..=k {
                let mut row = validate(&t, &(0..k).map(|j| j < count).collect::<Vec<_>>());
                assert_eq!(row[w as usize], count % 2 == 1);
                check_flips(&t, &mut row, 2 + k as u32..t.num_wires);
            }
        }
        let mut d = SsaDag::new();
        let [a, b, c] = inputs(&mut d, 0);
        let ab = d.and(a, b);
        let z = d.xor(ab, c);
        let n = d.not(z);
        let root = d.xor(n, ab);
        let mut t = table(3);
        let w = d.lower_into(&mut t, &[root])[0];
        assert_eq!(t.num_wires, 6);
        assert!(!validate(&t, &[true; 3])[w as usize]);
    }

    fn random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn all_windows_and_signed_trees() {
        let mut seed = 713;
        for k in 2..=17 {
            for width in [1, 2, 7, 31, 32, 33, 48, 63, 64] {
                for signed in [false, true] {
                    let mut d = SsaDag::new();
                    let mut z: SsaWord = inputs(&mut d, 0);
                    for i in 1..k {
                        let x = inputs(&mut d, i);
                        z = if signed { d.sub(z, x) } else { d.add(z, x) };
                    }
                    let mut t = table(64 * k);
                    let ids = d.lower_into(&mut t, &z[..width]);
                    let windows = width.div_ceil(32);
                    assert_eq!(
                        t.constraints
                            .iter()
                            .filter(|r| r.kind() == RowKind::Weighted)
                            .count(),
                        windows * if k <= 16 { 1 } else { 2 }
                    );
                    if k <= 16 {
                        assert_eq!(
                            t.num_wires as usize,
                            2 + 64 * k + width + windows * ((k - 1).ilog2() as usize + 1)
                        );
                    }
                    for special in [Some(0), Some(u64::MAX), None, None] {
                        let words: Vec<_> = (0..k)
                            .map(|_| special.unwrap_or_else(|| random(&mut seed)))
                            .collect();
                        let reference = words[1..].iter().fold(words[0], |a, &b| {
                            if signed {
                                a.wrapping_sub(b)
                            } else {
                                a.wrapping_add(b)
                            }
                        });
                        let mut row =
                            validate(&t, &words.into_iter().flat_map(bits).collect::<Vec<_>>());
                        for (j, &w) in ids.iter().enumerate() {
                            assert_eq!(
                                row[w as usize],
                                bits(reference)[j],
                                "{k} inputs, bit {j}, signed {signed}"
                            );
                        }
                        check_flips(&t, &mut row, 2 + t.public_ties..t.num_wires);
                    }
                }
            }
        }
    }

    #[test]
    fn nested_differences_across_four_windows() {
        let mut d = SsaDag::new();
        let [a, b, c, e, f]: [SsaWord<128>; 5] = from_fn(|i| inputs(&mut d, i));
        let ab = d.sub(a, b);
        let ef = d.sub(e, f);
        let right = d.sub(c, ef);
        let z = d.sub(ab, right);
        let mut t = table(5 * 128);
        let ids = d.lower_into(&mut t, &z);
        assert_eq!(t.num_wires, 2 + 5 * 128 + 128 + 4 * 3);
        assert_eq!(t.constraints.len(), 4);
        let mut seed = 911;
        for _ in 0..64 {
            let words: [u128; 5] =
                from_fn(|_| (u128::from(random(&mut seed)) << 64) | u128::from(random(&mut seed)));
            let [a, b, c, e, f] = words;
            let expected = a
                .wrapping_sub(b)
                .wrapping_sub(c.wrapping_sub(e.wrapping_sub(f)));
            let public: Vec<_> = words
                .into_iter()
                .flat_map(|x| (0..128).map(move |i| x >> i & 1 != 0))
                .collect();
            let mut row = validate(&t, &public);
            for (i, &w) in ids.iter().enumerate() {
                assert_eq!(row[w as usize], expected >> i & 1 != 0);
            }
            check_flips(&t, &mut row, 2 + t.public_ties..t.num_wires);
        }
    }

    #[test]
    fn carry_alone_preserves_the_inner_modulus() {
        let mut d = SsaDag::new();
        let [a, b, c]: [SsaWord<4>; 3] = from_fn(|i| inputs(&mut d, i));
        let ab = d.add(a, b);
        let (_, carry) = d.add_with_carry(ab, c);
        let mut t = table(12);
        let id = d.lower_into(&mut t, &[carry])[0];
        assert_eq!(t.constraints.len(), 2);
        for v in 0..4096u64 {
            let result = ((v & 15) + ((v >> 4) & 15)) & 15;
            let row = t.checked_row(&bits(v)[..12], &[]).unwrap();
            assert_eq!(row[id as usize], result + (v >> 8) > 15);
        }
        validate(&t, &[true; 12]);
    }

    #[test]
    fn exposed_carries_shared_and_permuted_operands() {
        let mut d = SsaDag::new();
        let a: SsaWord<3> = inputs(&mut d, 0);
        let b = inputs(&mut d, 1);
        let c = inputs(&mut d, 2);
        let ab = d.add(a, b);
        let (z, carry) = d.add_with_carry(ab, c);
        let (diff, borrow) = d.sub_with_borrow(ab, c);
        let rotated = d.add([ab[1], ab[2], ab[0]], c);
        let mut t = table(9);
        let ids = d.lower_into(
            &mut t,
            &[&z[..], &diff, &rotated, &[carry, borrow]].concat(),
        );
        for v in 0..512u64 {
            let a = v & 7;
            let b = v >> 3 & 7;
            let c = v >> 6;
            let ab = (a + b) & 7;
            let expected = [
                (ab + c) & 7,
                ab.wrapping_sub(c) & 7,
                ((ab >> 1 | ab << 2) + c) & 7,
            ];
            let mut row = validate(&t, &bits(v)[..9]);
            for (j, &id) in ids[..9].iter().enumerate() {
                assert_eq!(row[id as usize], bits(expected[j / 3])[j % 3]);
            }
            assert_eq!(row[ids[9] as usize], ab + c >= 8);
            assert_eq!(row[ids[10] as usize], ab < c);
            check_flips(&t, &mut row, ids.iter().copied());
        }
    }

    #[test]
    fn arbitrary_dags_against_wrapping_words() {
        let mut seed = 0x9e3779b97f4a7c15;
        for _ in 0..64 {
            let mut d = SsaDag::new();
            let mut dag: Vec<(SsaWord, u64)> = (0..4)
                .map(|i| (inputs(&mut d, i), random(&mut seed)))
                .collect();
            let public: Vec<_> = dag.iter().flat_map(|p| bits(p.1)).collect();
            for _ in 0..36 {
                let (a, x) = dag[random(&mut seed) as usize % dag.len()];
                let (b, y) = dag[random(&mut seed) as usize % dag.len()];
                let (c, v) = dag[random(&mut seed) as usize % dag.len()];
                let j = random(&mut seed) as usize % 64;
                let result = match random(&mut seed) % 10 {
                    0 => (d.add(a, b), x.wrapping_add(y)),
                    1 => (d.sub(a, b), x.wrapping_sub(y)),
                    2 => (d.xor_word(a, b), x ^ y),
                    3 => (d.and_word(a, b), x & y),
                    4 => (d.or_word(a, b), x | y),
                    5 => (d.slli(a, j), x << j),
                    6 => (d.srli(a, j), x >> j),
                    7 => (d.mux_word(c[j], a, b), if bits(v)[j] { x } else { y }),
                    8 => (d.not_word(a), !x),
                    _ => (SsaDag::constant(y), y),
                };
                dag.push(result);
            }
            let mut t = table(256);
            let mut roots = Vec::new();
            let mut expected = Vec::new();
            for &(xs, value) in &dag[35..] {
                let width = (random(&mut seed) % 64 + 1) as usize;
                roots.extend_from_slice(&xs[..width]);
                expected.extend_from_slice(&bits(value)[..width]);
            }
            let ids = d.lower_into(&mut t, &roots);
            let mut row = validate(&t, &public);
            assert_eq!(
                ids.iter().map(|&i| row[i as usize]).collect::<Vec<_>>(),
                expected
            );
            check_flips(&t, &mut row, ids);
        }
    }
}
