//! Private verification of single-table one-column SPLF60 receipts.
//!
//! Derive the folded outer key with `DirectCircuit::relation`. The batch
//! publishes the child key digest and the ordered statement commitment.
//! The product helpers are a small fixture for the CLI and benchmarks.
//! Like the parent protocol this is experimental. The witness builder
//! performs data-dependent work and has no constant-time guarantee.
//!
//! A receipt is existential, so work on the decoded fields. In particular a
//! response is represented by its signed coefficients and a rounded image.
//! The matrix checks the bounds needed to encode the response again.
//! The profile here requires first-block Slot8 draws and a residual
//! within 14 rounding bins. A receipt outside those stricter limits
//! can pass the native verifier but cannot be used in this circuit.
//! No acceptance flag, transcript challenge or projection is a public input.
use super::*;
use crate::hashes::{Block, IV};
use spliff_core::{
    codec::{self, DROP_T},
    field::*,
    srel::{Port, WireLink},
    transcript::{BEGIN_DOMAIN, NONCE_DOMAIN},
    HotwireLinkSpec, PrivacyMode, SpliffProof, TerminalProfile,
};
use spliff_prover::{try_prove_relation_with_profile, FusedTableEngine};
use spliff_verify::{terminal, VerifierKey};
use std::array::from_fn;
use zeroize::Zeroizing;

mod direct;
pub use direct::DirectCircuit;
pub mod key;
mod lattice;
pub mod split;
mod wire;
use lattice::lattice;

// A bit number identifies a value in the logical verification circuit.
// The lowering below assigns the physical .srel wires independently.
type Bits = Vec<u32>;
type Form = Vec<(u32, i128)>;

fn constant(x: u64, n: usize) -> Bits {
    (0..n).map(|i| ((x >> i) & 1) as u32).collect()
}
fn bytes(b: &[u8]) -> Bits {
    b.iter()
        .flat_map(|&x| (0..8).map(move |i| u32::from((x >> i) & 1)))
        .collect()
}
fn unsigned(e: &mut Form, v: &[u32], a: i128) {
    e.extend(v.iter().enumerate().map(|(j, &w)| (w, a << j)));
}
fn signed(e: &mut Form, v: &[u32], a: i128) {
    let (sign, rest) = v.split_last().unwrap();
    unsigned(e, rest, a);
    e.push((*sign, -(a << rest.len())));
}

/// The choice changes the outer verification key. Both layouts check
/// the same extension product. Schoolbook reproduces the initial trials.
#[derive(Clone, Copy, Debug, Default)]
pub enum SlotProduct {
    #[default]
    Ntt16,
    Schoolbook,
}

struct Graph {
    product: SlotProduct,
    values: Zeroizing<Vec<u8>>,
    stages: Vec<Stage>,
    record: bool,
}
impl Graph {
    fn new(record: bool, product: SlotProduct) -> Self {
        Self {
            product,
            values: Zeroizing::new(vec![0, 1]),
            stages: vec![],
            record,
        }
    }
    fn bits(&mut self, x: u64, n: usize) -> Bits {
        self.append((0..n).map(|j| ((x >> j) & 1) as u8))
    }
    fn data(&mut self, v: &[u8]) -> Bits {
        self.append(v.iter().flat_map(|&b| (0..8).map(move |j| (b >> j) & 1)))
    }
    fn append(&mut self, values: impl Iterator<Item = u8>) -> Bits {
        let start = self.values.len();
        self.values.extend(values);
        let end = u32::try_from(self.values.len()).expect("too many logical wires");
        (start as u32..end).collect()
    }
    fn value(&self, w: &[u32]) -> u64 {
        w.iter()
            .enumerate()
            .fold(0, |x, (i, &b)| x | ((self.values[b as usize] as u64) << i))
    }
    fn signed_value(&self, word: &[u32]) -> i64 {
        let shift = 64 - word.len();
        (self.value(word) as i64) << shift >> shift
    }
    fn stage(&mut self, name: &'static str, lanes: usize, build: impl Fn(&mut Kernel)) -> usize {
        if !self.record {
            return 0;
        }
        self.stages.push(Stage::new(name, lanes, build));
        self.stages.len() - 1
    }
    fn call(&mut self, id: usize, args: impl IntoIterator<Item = u32>) {
        if !self.record {
            return;
        }
        let stage = &mut self.stages[id];
        let start = stage.calls.len();
        stage.calls.extend(args);
        assert_eq!(
            stage.calls.len() - start,
            stage.k.inputs.len() / stage.lanes,
            "{}",
            stage.k.spec.name
        );
    }
}

fn is_contiguous(v: &[u32]) -> bool {
    !v.is_empty() && v.windows(2).all(|w| w[1] == w[0] + 1)
}

#[derive(Clone, Copy)]
struct LimbProduct {
    a: u32,
    b: u32,
    out: u32,
    a_bits: u8,
    b_bits: u8,
}

// Internal witnesses are derived by this plan. Only the accompanying
// SparseRows and the cross-table links constrain the assignment.
enum Eval {
    Not(u32, u32),
    Count(u32, usize, u32, u8),
    Rem(u32, usize, Form, i128),
    Mul(u32, u32, u32, u8, u8),
    Quotient(u32, usize, Vec<(u32, u32)>),
    Divide(u32, usize, Form, i128),
    Carry(u32, usize, Vec<(u32, i32)>),
}
struct Kernel {
    spec: TableSpec,
    inputs: Bits,
    eval: Vec<Eval>,
    products: Vec<LimbProduct>,
}
const RADIX_BITS: usize = 23;

impl Kernel {
    fn new(name: &str) -> Self {
        Self {
            spec: table(name, 0),
            inputs: vec![],
            eval: vec![],
            products: vec![],
        }
    }
    fn allocate(&mut self, n: usize) -> Bits {
        let base = self.spec.num_wires;
        self.spec.num_wires += n as u32;
        (base..self.spec.num_wires).collect()
    }
    fn hint(&mut self, n: usize) -> Bits {
        let w = self.allocate(n);
        for &dst in &w {
            self.spec.forward_schedule.push(BitSliceOp::Hint {
                dst,
                hint_idx: self.spec.num_hints,
            });
            self.spec.num_hints += 1;
        }
        w
    }
    fn input(&mut self, n: usize) -> Bits {
        let w = self.hint(n);
        self.inputs.extend_from_slice(&w);
        w
    }
    fn divide(&mut self, e: Form, d: i128, n: usize) -> Bits {
        let w = self.hint(n);
        self.eval.push(Eval::Divide(w[0], n, e, d));
        w
    }
    fn mul_unsigned(&mut self, a: &[u32], b: &[u32]) -> Bits {
        assert!(is_contiguous(a) && is_contiguous(b));
        assert!(a.len() + b.len() <= 59);
        let (a_bits, b_bits) = (a.len() as u8, b.len() as u8);
        let out = self.hint(a.len() + b.len());
        self.eval
            .push(Eval::Mul(out[0], a[0], b[0], a_bits, b_bits));
        self.products.push(LimbProduct {
            a: a[0],
            b: b[0],
            out: out[0],
            a_bits,
            b_bits,
        });
        out
    }
    // Reserve the biased sign in place, so the unsigned high limb
    // is contiguous. Only the original sign comes from the opening.
    fn signed_input(&mut self, width: usize) -> (Bits, Bits) {
        let mut x = self.input(width - 1);
        let mut biased = x.clone();
        let dst = self.allocate(1)[0];
        let sign = self.input(1)[0];
        self.spec
            .forward_schedule
            .push(BitSliceOp::Not { dst, a: sign });
        linear(&mut self.spec, [(dst, 1), (sign, 1), (1, -1)]);
        self.eval.push(Eval::Not(dst, sign));
        biased.push(dst);
        x.push(sign);
        (x, biased)
    }
    fn popcount(&mut self, x: &[u32]) -> Bits {
        assert!(is_contiguous(x));
        let out: Bits = Builder::new(&mut self.spec).popcount(x).collect();
        self.eval
            .push(Eval::Count(out[0], out.len(), x[0], x.len() as u8));
        out
    }
    // Split at 30 bits on the left and at 29 and 58 bits on the right.
    // Four 59-bit and two 32-bit products cover the entire rectangle.
    // The two high bits multiply both halves, including bits 57..59.
    fn mul60_limbs(&mut self, e: &mut Form, a: &[u32], b: &[u32]) {
        assert_eq!((a.len(), b.len()), (60, 60));
        for (i, x) in a.chunks_exact(30).enumerate() {
            for (j, z) in b.chunks(29).enumerate() {
                let p = self.mul_unsigned(x, z);
                unsigned(e, &p, 1 << (30 * i + 29 * j));
            }
        }
    }

    // One exact equation and one quotient for the entire dot product.
    fn dot60(&mut self, a: &[Bits], b: &[Bits], y: &[u32]) {
        assert!(matches!(a.len(), 1 | 2 | 4 | 8) && a.len() == b.len() && y.len() == 60);
        assert!(a.iter().chain(b).all(|v| v.len() == 60 && is_contiguous(v)));
        let n = 61 + a.len().ilog2() as usize;
        let q = self.hint(n);
        let terms = a.iter().zip(b).map(|(x, z)| (x[0], z[0])).collect();
        self.eval.push(Eval::Quotient(q[0], n, terms));
        let mut e = Vec::with_capacity((4 * 59 + 2 * 32) * a.len() + 2 * n + 60);
        for (x, z) in a.iter().zip(b) {
            self.mul60_limbs(&mut e, x, z);
        }
        unsigned(&mut e, &q, 399);
        unsigned(&mut e, &q, -(1 << 60));
        unsigned(&mut e, y, -1);
        self.zero(e);
    }
    fn equal(&mut self, a: &[u32], b: &[u32]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.chunks(32).zip(b.chunks(32)) {
            self.spec.constraints.push(SparseRow::weighted(
                x.iter()
                    .zip(y)
                    .enumerate()
                    .flat_map(|(i, (&u, &v))| [(u, 1, i as u8), (v, -1, i as u8)]),
            ));
        }
    }
    fn residue(&mut self, mut e: Form) {
        // Center the weights *after* shifting by the bit position. In a
        // fixed-key dot product this bounds the quotient by the number
        // of terms, independent of the original integer product width.
        for (_, c) in &mut e {
            if c.unsigned_abs() > (P60 / 2) as u128 {
                *c = i128::from(codec::centered(signed60(*c)));
            }
        }
        let magnitude = e.iter().map(|(_, k)| k.unsigned_abs()).sum::<u128>();
        assert!(magnitude <= i128::MAX as u128);
        let qbits = (magnitude / P60 as u128).max(1).ilog2() + 2;
        let q = self.divide(e.clone(), P60.into(), qbits as usize);
        signed(&mut e, &q, 399);
        signed(&mut e, &q, -(1 << 60));
        self.zero(e);
    }

    // Split an exact integer equality in radix 2^23. The carry has
    // enough signed bits for even an all-ones selection of either sign.
    // Byte digits keep every coefficient within the weighted-row format.
    fn zero(&mut self, e: Form) {
        const B: usize = RADIX_BITS;
        let mut digits: [Form; 128usize.div_ceil(B)] = from_fn(|_| Vec::new());
        for (w, k) in e {
            let sign = k.signum();
            let mut x = k.unsigned_abs();
            while x != 0 {
                let j = x.trailing_zeros() as usize;
                let v = (x >> j) & ((1 << (B - j % B).min(7)) - 1);
                digits[j / B].push((w, sign * ((v as i128) << (j % B))));
                x -= v << j;
            }
        }
        let count = digits
            .iter()
            .rposition(|d| !d.is_empty())
            .map_or(0, |i| i + 1);
        let mut last = vec![];
        for (i, mut f) in digits.into_iter().take(count).enumerate() {
            if !last.is_empty() {
                signed(&mut f, &last, 1);
            }
            if f.len() > 60000 {
                let mut parts = vec![];
                for part in f.chunks(48000) {
                    let sum = self.divide(part.to_vec(), 1, 40);
                    let mut check = Vec::with_capacity(sum.len());
                    signed(&mut check, &sum, -1);
                    self.spec
                        .constraints
                        .push(Self::weighted_form(part.iter().copied().chain(check)));
                    signed(&mut parts, &sum, 1);
                }
                f = parts;
            }
            if i + 1 < count {
                let max = f.iter().map(|p| p.1.unsigned_abs()).sum::<u128>() >> B;
                let n = (128 - max.leading_zeros() + 1) as usize;
                // Combine the byte pieces of each digit for evaluation.
                // The constrained form still uses the individual pieces.
                last = self.hint(n);
                let mut terms = Vec::new();
                for run in f.chunk_by(|a, b| a.0 == b.0) {
                    let k = run.iter().map(|t| t.1).sum::<i128>();
                    if let Ok(k) = i32::try_from(k) {
                        terms.push((run[0].0, k));
                    } else {
                        // Partial sums on very wide rows can have 40 bits.
                        terms.clear();
                        break;
                    }
                }
                self.eval.push(if terms.is_empty() {
                    Eval::Divide(last[0], n, f.clone(), 1 << B)
                } else {
                    Eval::Carry(last[0], n, terms)
                });
                signed(&mut f, &last, -(1 << B));
            }
            assert!(f.len() <= u16::MAX as usize);
            self.spec.constraints.push(Self::weighted_form(f));
        }
    }
    fn weighted_form(terms: impl IntoIterator<Item = (u32, i128)>) -> SparseRow {
        SparseRow::weighted(terms.into_iter().map(|(w, k)| {
            let shift = k.trailing_zeros().min(34);
            (w, i8::try_from(k >> shift).unwrap(), shift as u8)
        }))
    }
    fn canonical(&mut self, w: &[u32]) {
        // 2^60 - 399 = (2^51 - 1)*512 + 113.
        // Carry out of the low nine bits plus 399 forbids an all-one prefix.
        let mut low = vec![(1, 399)];
        unsigned(&mut low, &w[..9], 1);
        let y = self.divide(low.clone(), 1, 10);
        unsigned(&mut low, &y, -1);
        self.zero(low);
        let mut f = vec![(1, 51), (y[9], -1)];
        f.extend(w[9..].iter().map(|&w| (w, -1)));
        self.nonnegative(f, 6);
    }
    fn nonnegative(&mut self, mut e: Form, n: usize) {
        let slack = self.divide(e.clone(), 1, n);
        unsigned(&mut e, &slack, -1);
        self.zero(e);
    }
}

struct Stage {
    k: Kernel,
    lanes: usize,
    calls: Bits,
}

struct EmittedStage {
    id: u16,
    count: usize,
    #[cfg(test)]
    lanes: usize,
    #[cfg(test)]
    num_calls: usize,
    inputs: Bits,
    calls: Bits,
    const_in_stage: Vec<bool>,
    products: Vec<LimbProduct>,
}

struct Hints {
    rows: usize,
    words: Zeroizing<Vec<u32>>,
}
impl TableInputStream for Hints {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], h: &mut [u32]) {
        use rayon::prelude::*;

        assert!(start <= self.total_rows() && n as u64 <= self.total_rows() - start);
        public.fill(0);
        let p = self.rows.div_ceil(32);
        let off = start as usize;
        let shift = off % 32;
        let m = n.div_ceil(32);
        if m == 0 {
            h.fill(0);
            return;
        }
        let (live, extra) = h.split_at_mut(self.words.len() / p * m);
        extra.fill(0);
        if n == self.rows {
            live.copy_from_slice(&self.words);
            return;
        }
        let copy = |(src, dst): (&[u32], &mut [u32])| {
            let src = &src[off / 32..];
            if shift == 0 {
                dst.copy_from_slice(&src[..m]);
            } else {
                for (out, pair) in dst.iter_mut().zip(src.windows(2)) {
                    *out = (pair[0] >> shift) | (pair[1] << (32 - shift));
                }
                if src.len() == m {
                    dst[m - 1] = src[m - 1] >> shift;
                }
            }
            if n % 32 != 0 {
                dst[m - 1] &= (1 << (n % 32)) - 1;
            }
        };
        if live.len() >= 65536 {
            self.words
                .par_chunks_exact(p)
                .zip(live.par_chunks_exact_mut(m))
                .for_each(copy);
        } else {
            self.words
                .chunks_exact(p)
                .zip(live.chunks_exact_mut(m))
                .for_each(copy);
        }
    }
}

// Pack eight consecutive 0/1 bytes into the high byte of a product.
// Each input contributes to a distinct bit, so no column carries.
fn read_bits(bits: &[u8], start: u32, n: u8) -> u64 {
    let (chunks, tail) = bits[start as usize..][..usize::from(n)].as_chunks::<8>();
    let mut value = tail.iter().rev().fold(0u64, |x, &b| 2 * x + u64::from(b));
    for &chunk in chunks.iter().rev() {
        let byte = u64::from_le_bytes(chunk).wrapping_mul(0x0102_0408_1020_4080) >> 56;
        value = (value << 8) | byte;
    }
    value
}

fn write_bits(dst: &mut [u8], start: u32, n: usize, x: i128) {
    for (i, bit) in dst[start as usize..][..n].iter_mut().enumerate() {
        *bit = ((x >> i) & 1) as u8;
    }
}

enum Assignments {
    KeyOnly(usize),
    Private(Vec<Zeroizing<Vec<u8>>>),
}

impl Assignments {
    fn count(&self) -> usize {
        match self {
            Self::KeyOnly(n) => *n,
            Self::Private(values) => values.len(),
        }
    }
}

impl Kernel {
    fn evaluate(&self, bits: &mut [u8]) {
        for op in &self.eval {
            match op {
                Eval::Not(w, sign) => bits[*w as usize] = bits[*sign as usize] ^ 1,
                Eval::Count(w, n, start, len) => {
                    let count = read_bits(bits, *start, *len).count_ones();
                    write_bits(bits, *w, *n, i128::from(count));
                }
                Eval::Rem(w, n, f, m) => {
                    let sum = f
                        .iter()
                        .fold(0i128, |s, &(v, k)| s + bits[v as usize] as i128 * k);
                    write_bits(bits, *w, *n, sum.rem_euclid(*m));
                }
                Eval::Quotient(w, n, operands) => {
                    let word = |start| i128::from(read_bits(bits, start, 60));
                    let total: i128 = operands.iter().map(|&(a, b)| word(a) * word(b)).sum();
                    write_bits(bits, *w, *n, total / i128::from(P60));
                }
                Eval::Mul(out, a, b, a_bits, b_bits) => {
                    let prod = read_bits(bits, *a, *a_bits) * read_bits(bits, *b, *b_bits);
                    write_bits(
                        bits,
                        *out,
                        usize::from(*a_bits) + usize::from(*b_bits),
                        i128::from(prod),
                    );
                }
                Eval::Carry(w, n, f) => {
                    let sum = f.iter().fold(0i64, |s, &(v, k)| {
                        s + i64::from(bits[v as usize]) * i64::from(k)
                    });
                    write_bits(bits, *w, *n, i128::from(sum >> RADIX_BITS));
                }
                Eval::Divide(w, n, f, d) => {
                    let sum = f
                        .iter()
                        .fold(0i128, |s, &(v, k)| s + bits[v as usize] as i128 * k);
                    write_bits(bits, *w, *n, sum / d);
                }
            }
        }
    }

    // Only hints enter the stream. The hash tables compute their outputs
    // in the forward schedule and need no scratch for those operations.
    fn pack(&self, calls: &[u32], count: usize, values: &[Zeroizing<Vec<u8>>]) -> Hints {
        let rows = values.len().checked_mul(count).expect("stage row count");
        let pitch = rows.div_ceil(32);
        let hints = self.spec.num_hints as usize;
        let mut words = Zeroizing::new(vec![0; pitch.checked_mul(hints).expect("stage hint size")]);
        let mut sources = vec![0; hints];
        for op in &self.spec.forward_schedule {
            if let BitSliceOp::Hint { dst, hint_idx } = *op {
                sources[hint_idx as usize] = dst;
            }
        }
        let width = self.inputs.len();
        let stride = (self
            .inputs
            .iter()
            .chain(&sources)
            .max()
            .copied()
            .unwrap_or(1)
            + 1) as usize;
        let mut scratch = Zeroizing::new(vec![0; rows.min(32) * stride]);
        for group in 0..pitch {
            let first = group * 32;
            let active = (rows - first).min(32);
            let tile = &mut scratch[..active * stride];
            for (r, bits) in (first..).zip(tile.chunks_exact_mut(stride)) {
                let data = &values[r / count];
                let args = &calls[(r % count) * width..][..width];
                bits[1] = 1;
                for (&dst, &src) in self.inputs.iter().zip(args) {
                    bits[dst as usize] = data[src as usize];
                }
                self.evaluate(bits);
            }
            // Each transpose writes complete planes once. Inactive lanes
            // stay zero, including when a tile crosses child boundaries.
            for (block, src) in sources.chunks(32).enumerate() {
                let mut lanes = [0; 32];
                if is_contiguous(src) {
                    for (word, bits) in lanes.iter_mut().zip(tile.chunks_exact(stride)) {
                        *word = read_bits(bits, src[0], src.len() as u8) as u32;
                    }
                } else {
                    for (word, bits) in lanes.iter_mut().zip(tile.chunks_exact(stride)) {
                        for (j, &v) in src.iter().enumerate() {
                            *word |= u32::from(bits[v as usize]) << j;
                        }
                    }
                }
                spliff_core::srel::transpose32(&mut lanes);
                for (j, &plane) in lanes[..src.len()].iter().enumerate() {
                    words[(32 * block + j) * pitch + group] = plane;
                }
            }
        }
        Hints { rows, words }
    }
}

impl Stage {
    fn new(name: &'static str, lanes: usize, build: impl Fn(&mut Kernel)) -> Self {
        let mut k = Kernel::new(name);
        for _ in 0..lanes {
            build(&mut k);
        }
        // Even at 1024 columns, L1 * K * 127 is strictly below P60/2.
        // Check the actual emitted coefficients, including all carry bits.
        const L1: u64 = 1 << 42;
        const _: () = assert!(L1 * 1024 * 127 < P60 / 2);
        assert!(
            k.spec
                .constraints
                .iter()
                .all(|r| { r.coefficients().map(|(_, c)| c.unsigned_abs()).sum::<u64>() <= L1 }),
            "{name} exceeds the folded row bound"
        );
        Self {
            k,
            lanes,
            calls: vec![],
        }
    }

    #[cfg(test)]
    fn emit(self, w: &mut Witness, assignments: &Assignments) {
        let id = w.srel.tables.len() as u16;
        let (t, hints, stage) = self.build(id, assignments);
        w.push(t, hints);
        if !stage.products.is_empty() {
            let hw = w.srel.hotwire.get_or_insert_with(|| HotwireLinkSpec {
                regions: vec![],
                virtual_reads: vec![],
                bindings: vec![],
            });
            for p in stage.products {
                hw.bindings.push(WireLink::Product {
                    table: id,
                    a: p.a,
                    b: p.b,
                    out: p.out,
                    a_bits: p.a_bits,
                    b_bits: p.b_bits,
                });
            }
        }
    }

    fn build(mut self, id: u16, assignments: &Assignments) -> (TableSpec, Hints, EmittedStage) {
        let width = self.k.inputs.len();
        let arity = width / self.lanes;
        let num_calls = self.calls.len() / arity;
        let count = num_calls.div_ceil(self.lanes);
        // Pack lanes once, including the replicated last call in a partial row.
        for _ in num_calls..count * self.lanes {
            self.calls.extend_from_within(self.calls.len() - arity..);
        }
        let mut const_in_stage = vec![false; width];
        for (i, &inp) in self.k.inputs.iter().enumerate() {
            let first = self.calls[i];
            if first < 2
                && self
                    .calls
                    .chunks_exact(width)
                    .skip(1)
                    .all(|row| row[i] == first)
            {
                if first == 0 {
                    linear(&mut self.k.spec, [(inp, 1)]);
                } else {
                    linear(&mut self.k.spec, [(inp, 1), (1, -1)]);
                }
                const_in_stage[i] = true;
            }
        }
        let hints = match assignments {
            Assignments::KeyOnly(_) => Hints {
                rows: 0,
                words: Zeroizing::new(vec![]),
            },
            Assignments::Private(values) => self.k.pack(&self.calls, count, values),
        };
        let inputs = self.k.inputs;
        let products = self.k.products;
        (
            self.k.spec,
            hints,
            EmittedStage {
                id,
                count,
                #[cfg(test)]
                lanes: self.lanes,
                #[cfg(test)]
                num_calls,
                inputs,
                calls: self.calls,
                const_in_stage,
                products,
            },
        )
    }
}

fn emit_pins(
    bindings: &mut Vec<WireLink>,
    table: u16,
    j: usize,
    count: usize,
    num_children: usize,
    pins: &mut [(u32, u8)],
) {
    pins.sort_unstable_by_key(|&(w, _)| w);
    let mut i = 0;
    while i < pins.len() {
        let start_w = pins[i].0;
        let mut val = u64::from(pins[i].1);
        let mut len = 1usize;
        while i + len < pins.len() && len < 64 && pins[i + len].0 == start_w + len as u32 {
            val |= u64::from(pins[i + len].1) << len;
            len += 1;
        }
        let port = Port(table, j as u32, start_w);
        bindings.push(if num_children == 1 {
            WireLink::Pin(port, len as u8, val)
        } else {
            WireLink::PinStride(port, len as u8, val, num_children as u16, count as u32)
        });
        i += len;
    }
}

fn emit_copies(
    bindings: &mut Vec<WireLink>,
    t_dst: u16,
    j_dst: usize,
    count_dst: usize,
    stage_counts: &[usize],
    num_children: usize,
    copies: &mut [((u16, usize, u32), u32)],
) {
    copies.sort_unstable_by_key(|&(_, w_dst)| w_dst);
    let mut i = 0;
    while i < copies.len() {
        let ((t0, j0, w0_start), w_dst_start) = copies[i];
        let mut len = 1usize;
        while i + len < copies.len() && len < usize::from(u16::MAX) {
            let ((tn, jn, wn), wd) = copies[i + len];
            if tn == t0 && jn == j0 && wn == w0_start + len as u32 && wd == w_dst_start + len as u32
            {
                len += 1;
            } else {
                break;
            }
        }
        let a = Port(t0, j0 as u32, w0_start);
        let b = Port(t_dst, j_dst as u32, w_dst_start);
        bindings.push(if num_children == 1 {
            WireLink::Copy(a, b, len as u16)
        } else {
            WireLink::CopyStride(
                a,
                b,
                len as u16,
                num_children as u16,
                stage_counts[t0 as usize] as u32,
                count_dst as u32,
            )
        });
        i += len;
    }
}

// Maximal runs of consecutive wires in one physical row, as (offset, length).
fn runs(ports: &[(u16, usize, u32)], max: usize) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut i = 0;
    while i < ports.len() {
        let (t0, j0, w0) = ports[i];
        let mut len = 1;
        while i + len < ports.len() && len < max && ports[i + len] == (t0, j0, w0 + len as u32) {
            len += 1;
        }
        out.push((i, len));
        i += len;
    }
    out
}

/// The public row of a lowered relation. Every statement byte is one of
/// these public wires. Nothing follows them.
enum Output {
    /// `[child key, out]`. The chaining value of the first child is pinned
    /// to zero and each later child continues from its predecessor.
    Batch,
    /// `[child key, previous, out, extra..]` for exactly one child, whose
    /// chaining value is copied from the `previous` public wires. Each
    /// extra entry publishes 256 logical bits of the circuit.
    Extension {
        name: &'static str,
        previous: [u8; 32],
        extra: Vec<(Bits, [u8; 32])>,
    },
}

fn lower(
    stages: Vec<Stage>,
    assignments: Assignments,
    vk: [u8; 32],
    iv: Bits,
    out: Bits,
    digest: [u8; 32],
    output: Output,
) -> Result<Witness> {
    let num_children = assignments.count();
    let (name, table_name, statement) = match &output {
        Output::Batch => ("splf60-direct-batch", "batch-output", [vk, digest].concat()),
        Output::Extension {
            name,
            previous,
            extra,
        } => {
            assert_eq!(num_children, 1, "an extension verifies one child");
            let mut s = [vk, *previous, digest].concat();
            for (bits, value) in extra {
                assert_eq!(bits.len(), 256);
                s.extend(value);
            }
            (*name, "chain-output", s)
        }
    };
    let mut w = Witness::new(name, &[]);
    // Preserve table order and numbering even when workers finish out of order.
    let stages: Vec<_> = stages.into_iter().filter(|s| !s.calls.is_empty()).collect();
    let build = |(i, stage): (usize, Stage)| stage.build(i as u16, &assignments);
    let built: Vec<_> = if matches!(assignments, Assignments::Private(_)) {
        use rayon::prelude::*;
        stages.into_par_iter().enumerate().map(build).collect()
    } else {
        stages.into_iter().enumerate().map(build).collect()
    };
    let mut emitted = Vec::with_capacity(built.len());
    for (table, hints, stage) in built {
        if hints.rows == 0 {
            w.srel.tables.push(table);
        } else {
            w.push(table, hints);
        }
        emitted.push(stage);
    }
    let stage_counts: Vec<usize> = emitted.iter().map(|s| s.count).collect();
    let mut t = table(table_name, 0);
    t.public_ties = 8 * statement.len() as u32;
    t.num_wires += t.public_ties;
    for (j, v) in bytes(&vk).into_iter().enumerate() {
        linear(&mut t, [(2 + j as u32, 1), (v, -1)]);
    }
    let out_id = w.output_table(t, 1, Some(statement.clone()), 1, |_, _| {});

    let mut bindings = Vec::new();
    // Logical IDs are dense. Keep their first physical occurrence in
    // a flat vector instead of hashing every bit of every argument.
    let mut canonical = vec![
        None;
        emitted
            .iter()
            .flat_map(|s| &s.calls)
            .copied()
            .max()
            .unwrap_or(1) as usize
            + 1
    ];
    for s in &emitted {
        for &p in &s.products {
            bindings.push(WireLink::Product {
                table: s.id,
                a: p.a,
                b: p.b,
                out: p.out,
                a_bits: p.a_bits,
                b_bits: p.b_bits,
            });
        }
        let mut pins = Vec::new();
        let mut copies = Vec::new();
        for (j, args) in s.calls.chunks_exact(s.inputs.len()).enumerate() {
            pins.clear();
            copies.clear();
            for (i, &wire) in s.inputs.iter().enumerate() {
                let id = args[i];
                if id < 2 {
                    if !s.const_in_stage[i] {
                        pins.push((wire, id as u8));
                    }
                } else if let Some(src) = canonical[id as usize] {
                    copies.push((src, wire));
                } else {
                    canonical[id as usize] = Some((s.id, j, wire));
                }
            }
            emit_pins(&mut bindings, s.id, j, s.count, num_children, &mut pins);
            emit_copies(
                &mut bindings,
                s.id,
                j,
                s.count,
                &stage_counts,
                num_children,
                &mut copies,
            );
        }
    }

    let port = |id: &u32| canonical[*id as usize].expect("a public value is used by no stage");
    let iv_ports: Vec<(u16, usize, u32)> = iv.iter().map(port).collect();
    let out_ports: Vec<(u16, usize, u32)> = out.iter().map(port).collect();
    // The 256 public wires that follow the child key and `n` earlier digests.
    let public = |n: usize, i: usize| Port(out_id, 0, (258 + 256 * n + i) as u32);
    // Values copied to public wires: (physical bits, digest index, child).
    let mut ties = vec![];
    match &output {
        Output::Batch => {
            // Pin initial child IV = 0.
            for (i, len) in runs(&iv_ports, 64) {
                let (t0, j0, w0) = iv_ports[i];
                bindings.push(WireLink::Pin(Port(t0, j0 as u32, w0), len as u8, 0));
            }
        }
        // The chaining value of the only child is the `previous` public input.
        Output::Extension { .. } => ties.push((iv_ports.clone(), 0, 0)),
    }
    // Chain out[child c] -> iv[child c + 1].
    for c in 0..num_children.saturating_sub(1) {
        let mut i = 0;
        while i < out_ports.len() {
            let (to, jo, wo) = out_ports[i];
            let (ti, ji, wi) = iv_ports[i];
            let mut len = 1usize;
            while i + len < out_ports.len() && len < usize::from(u16::MAX) {
                let (ton, jon, won) = out_ports[i + len];
                let (tin, jin, win) = iv_ports[i + len];
                if ton == to
                    && jon == jo
                    && won == wo + len as u32
                    && tin == ti
                    && jin == ji
                    && win == wi + len as u32
                {
                    len += 1;
                } else {
                    break;
                }
            }
            bindings.push(WireLink::Copy(
                Port(to, (c * stage_counts[to as usize] + jo) as u32, wo),
                Port(ti, ((c + 1) * stage_counts[ti as usize] + ji) as u32, wi),
                len as u16,
            ));
            i += len;
        }
    }
    // The final child output digest follows the child key (batch) or
    // the previous value (extension).
    ties.push((out_ports, ties.len(), num_children - 1));
    if let Output::Extension { extra, .. } = &output {
        for (n, (bits, _)) in extra.iter().enumerate() {
            ties.push((bits.iter().map(port).collect(), 2 + n, 0));
        }
    }
    for (ports, n, child) in ties {
        for (i, len) in runs(&ports, usize::from(u16::MAX)) {
            let (t0, j0, w0) = ports[i];
            bindings.push(WireLink::Copy(
                Port(t0, (child * stage_counts[t0 as usize] + j0) as u32, w0),
                public(n, i),
                len as u16,
            ));
        }
    }

    // Fix each table extent in the key independently of witness data.
    // The verifier reads this suffix to construct its SPLIFF-APP trailer.
    for (t, rows) in stage_counts
        .iter()
        .map(|n| n * num_children)
        .chain([1])
        .enumerate()
    {
        bindings.push(WireLink::Pin(
            Port(t.try_into()?, (rows - 1).try_into()?, 0),
            1,
            0,
        ));
    }
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![(out_id, vec![], vec![], vec![])],
        virtual_reads: vec![],
        bindings,
    });
    let framed = key::framed_statement(&w.srel, &statement).ok_or("invalid table extents")?;
    if matches!(assignments, Assignments::Private(_)) && framed != w.statement {
        return Err("stage counts differ from the generated key".into());
    }
    w.statement = framed;
    #[cfg(test)]
    if matches!(assignments, Assignments::Private(_))
        && std::env::var_os("SPLIFF_RECURSION_PROFILE").is_some()
    {
        tests::profile_stages(&w, &emitted);
    }
    Ok(w)
}

// Use the same weighted addition and affine XOR schedules for the
// transcript and the XOF. Both export their computed feed-forward wires.
fn blake_kernel(k: &mut Kernel, xof: bool) {
    let mut spec = if xof {
        hashes::xof_block()
    } else {
        hashes::blake3_tree_spec()
    };
    let end = if xof { 514 } else { 258 };
    assert_eq!(spec.num_hints, 896);
    for op in &spec.forward_schedule {
        if let BitSliceOp::Hint { dst, hint_idx } = *op {
            assert_eq!(dst, end + hint_idx);
            k.inputs.push(dst);
        }
    }
    k.inputs.extend(2..end);
    spec.name = std::mem::take(&mut k.spec.name);
    k.spec = spec;
}

struct Hashes {
    full: usize,
    xof: usize,
}
impl Hashes {
    fn new(g: &mut Graph) -> Self {
        Self {
            full: g.stage("blake3", 1, |k| blake_kernel(k, false)),
            xof: g.stage("blake3-xof", 1, |k| blake_kernel(k, true)),
        }
    }
    fn compress(
        &self,
        g: &mut Graph,
        cv: &[u32],
        buf: &[u32],
        counter: usize,
        flags: u32,
        xof: bool,
    ) -> Bits {
        let b = Block {
            cv: from_fn(|i| g.value(&cv[32 * i..32 * i + 32]) as u32),
            words: from_fn(|i| {
                g.value(&buf[(32 * i).min(buf.len())..(32 * i + 32).min(buf.len())]) as u32
            }),
            len: (buf.len() / 8) as u32,
            flags,
            counter: counter as u64,
        };
        let words = b.blake16();
        let output = &words[..if xof { 16 } else { 8 }];
        let bits = output
            .iter()
            .flat_map(|&v| (0..32).map(move |j| ((v >> j) & 1) as u8));
        // Only logical constants qualify. A private zero is still a wire.
        if cv.iter().chain(buf).all(|&w| w < 2) {
            return bits.map(u32::from).collect();
        }
        let result = g.append(bits);
        if g.record {
            let params = [b.len, flags, b.counter as u32, (b.counter >> 32) as u32];
            let args = cv
                .iter()
                .chain(buf)
                .copied()
                .chain(std::iter::repeat_n(0, 512 - buf.len()))
                .chain(
                    params
                        .into_iter()
                        .flat_map(|x| (0..32).map(move |i| (x >> i) & 1)),
                )
                .chain(result.iter().copied());
            g.call(if xof { self.xof } else { self.full }, args);
        }
        result
    }
    fn hash(&self, g: &mut Graph, input: &[u32]) -> Bits {
        if input.len() <= 512 {
            return self.short_hash(g, input);
        }
        let key: Bits = IV.iter().flat_map(|&x| constant(x.into(), 32)).collect();
        let mut tree = Framed {
            cv: key.clone(),
            key,
            buf: input.to_vec(),
            blocks: 0,
            chunks: 0,
            stack: vec![],
        };
        tree.finish(g, self, 0)
    }
    fn short_hash(&self, g: &mut Graph, input: &[u32]) -> Bits {
        assert!(input.len() <= 512);
        let cv: Bits = IV.iter().flat_map(|&x| constant(x.into(), 32)).collect();
        self.compress(g, &cv, input, 0, 11, false)
    }
}

// Typed transcript bytes including the output frames between squeezes.
// Cache completed blocks while appending, including completed subtrees.
struct Framed {
    buf: Bits,
    cv: Bits,
    key: Bits,
    chunks: usize,
    blocks: usize,
    stack: Vec<Bits>,
}
impl Framed {
    fn new(domain: &[u8; 32], seed: Bits) -> Self {
        let key = bytes(domain);
        Self {
            buf: [bytes(b"SPLIFF-PM60-V2"), seed].concat(),
            cv: key.clone(),
            key,
            chunks: 0,
            blocks: 0,
            stack: vec![],
        }
    }
    fn frame(&mut self, kind: u8, label: &[u8], len: usize) {
        self.buf.extend(constant(kind.into(), 8));
        self.buf.extend(constant(label.len() as u64, 64));
        self.buf.extend(bytes(label));
        self.buf.extend(constant(len as u64, 64));
    }
    fn add(&mut self, kind: u8, label: &[u8], bits: &[u32]) {
        self.frame(kind, label, bits.len() / 8);
        self.buf.extend_from_slice(bits);
    }
    fn number(&mut self, x: u64) {
        self.add(2, &[], &constant(x, 64));
    }
    fn rings(&mut self, label: &[u8], words: &[Bits]) {
        self.frame(4, label, words.len() * 8);
        for x in words {
            self.buf.extend(x);
            self.buf.resize(self.buf.len() + 64 - x.len(), 0);
        }
    }
    // Keep the last block pending, even when full. It might be the root.
    fn flush(&mut self, g: &mut Graph, h: &Hashes) {
        self.flush_mode(g, h, 16);
    }
    fn flush_mode(&mut self, g: &mut Graph, h: &Hashes, mode: u32) {
        let consumed = (self.buf.len() - 1) / 512 * 512;
        for b in self.buf[..consumed].chunks_exact(512) {
            let flags = mode + u32::from(self.blocks == 0) + 2 * u32::from(self.blocks == 15);
            self.cv = h.compress(g, &self.cv, b, self.chunks, flags, false);
            self.blocks += 1;
            if self.blocks == 16 {
                self.chunks += 1;
                self.blocks = 0;
                let mut v = std::mem::replace(&mut self.cv, self.key.clone());
                for _ in 0..self.chunks.trailing_zeros() {
                    v = h.compress(
                        g,
                        &self.key,
                        &[self.stack.pop().unwrap(), v].concat(),
                        0,
                        mode + 4,
                        false,
                    );
                }
                self.stack.push(v);
            }
        }
        self.buf.drain(..consumed);
    }
    fn finish(&mut self, g: &mut Graph, h: &Hashes, mode: u32) -> Bits {
        self.flush_mode(g, h, mode);
        let flags = mode + 2 + u32::from(self.blocks == 0) + 8 * u32::from(self.stack.is_empty());
        let mut d = h.compress(g, &self.cv, &self.buf, self.chunks, flags, false);
        for (i, left) in self.stack.iter().enumerate().rev() {
            d = h.compress(
                g,
                &self.key,
                &[left.clone(), d].concat(),
                0,
                mode + 4 + 8 * u32::from(i == 0),
                false,
            );
        }
        d
    }
    fn squeeze(&mut self, g: &mut Graph, h: &Hashes, label: &[u8]) -> Bits {
        self.frame(5, label, 32);
        let d = self.finish(g, h, 16);
        self.add(6, &[], &d);
        d
    }
}

type Ext = [Bits; 8];
fn fixed(x: u64) -> Bits {
    constant(x, 60)
}
fn is_one(x: &Ext) -> bool {
    x.iter()
        .flatten()
        .enumerate()
        .all(|(i, &w)| w == u32::from(i == 0))
}
fn scalar(x: u64) -> Ext {
    from_fn(|i| fixed(if i == 0 { x } else { 0 }))
}

impl Kernel {
    fn reduced(&mut self, mut e: Form) -> Bits {
        let x = self.hint(60);
        self.eval.push(Eval::Rem(x[0], 60, e.clone(), P60.into()));
        unsigned(&mut e, &x, -1);
        self.residue(e);
        x
    }
    fn ext(&mut self) -> Ext {
        from_fn(|_| self.input(60))
    }
    fn slot_mul(&mut self) {
        let a = self.ext();
        let b = self.ext();
        let y = self.ext();
        for i in 0..8 {
            let mut lo = vec![];
            let mut hi = vec![];
            for j in 0..8 {
                self.mul60_limbs(
                    if j <= i { &mut lo } else { &mut hi },
                    &a[j],
                    &b[(8 + i - j) % 8],
                );
            }
            // Fold the twist into each fixed coefficient before
            // multiplying it by a bit. This leaves one residue per output.
            lo.extend(
                hi.into_iter()
                    .map(|(w, c)| (w, i128::from(codec::centered(mul60(signed60(c), ZETA16))))),
            );
            unsigned(&mut lo, &y[i], -1);
            self.residue(lo);
        }
    }

    // Evaluate zero-padded inputs at all 16 roots. The degree-14 product
    // must be interpolated *before* reduction by X^8 - twist. Evaluating
    // the already reduced y at the cyclic roots would lose the wrap term.
    fn spectrum<const N: usize>(&mut self) {
        let pairs: [_; N] = from_fn(|_| (self.ext(), self.ext()));
        let roots: [u64; 16] = from_fn(|j| pow60(ZETA16, j as u64));
        let products: [Bits; 16] = from_fn(|_| self.input(60));
        for (k, y) in products.iter().enumerate() {
            // For a tie image, evaluate z0*data - c*ties at this root.
            // Negate the challenge in the linear transform so both terms
            // use the same unsigned dot product and quotient.
            let mut eval = |input: &Ext, sign: i128| {
                let mut e = Vec::with_capacity(8 * 60);
                for (j, x) in input.iter().enumerate() {
                    let c = codec::centered(roots[k * j % 16]);
                    unsigned(&mut e, x, sign * i128::from(c));
                }
                self.reduced(e)
            };
            let a: [_; N] = from_fn(|i| eval(&pairs[i].0, if i == 0 { 1 } else { -1 }));
            let b: [_; N] = from_fn(|i| eval(&pairs[i].1, 1));
            self.dot60(&a, &b, y);
        }
    }

    fn interpolate(&mut self, twist: u64) {
        let products: [Bits; 16] = from_fn(|_| self.input(60));
        let y = self.ext();
        let roots: [u64; 16] = from_fn(|j| pow60(ZETA16, j as u64));
        // 16 y_j = sum_k zeta^(-kj) (1 + (-1)^k twist) P_k.
        // Centering each fixed weight bounds the sum by 16*2^119.
        for (j, output) in y.iter().enumerate() {
            let mut e = vec![];
            for (k, p) in products.iter().enumerate() {
                let fold = if k % 2 == 0 {
                    add60(1, twist)
                } else {
                    sub60(1, twist)
                };
                let weight = mul60(roots[(16 - j) * k % 16], fold);
                unsigned(&mut e, p, codec::centered(weight).into());
            }
            unsigned(&mut e, output, -16);
            self.residue(e);
        }
    }
}
// Eight 120-bit products fit together without intermediate reductions.
fn dot_value(g: &Graph, a: &[Bits], b: &[Bits]) -> u64 {
    assert!(a.len() == b.len() && a.len() <= 8);
    let total: u128 = a
        .iter()
        .zip(b)
        .map(|(x, y)| u128::from(g.value(x)) * u128::from(g.value(y)))
        .sum();
    (total % u128::from(P60)) as u64
}

struct Arithmetic {
    schoolbook: Option<usize>,
    mul_twisted: SlotStages,
    dot: usize,
    add: usize,
    half: usize,
    canon: usize,
}
impl Arithmetic {
    fn new(g: &mut Graph) -> Self {
        let canon = g.stage("canonical", 8, |k| {
            let w = k.input(60);
            k.canonical(&w);
        });
        let mul_twisted = slot_mul_stages(g);
        let schoolbook = matches!(g.product, SlotProduct::Schoolbook)
            .then(|| g.stage("slot8", 1, Kernel::slot_mul));
        let dot = g.stage("projection", 1, |k| {
            let a = k.ext();
            let b = k.ext();
            let y = k.input(60);
            k.dot60(&a, &b, &y);
        });
        let add = g.stage("field-add", 4, |k| {
            let mut f = vec![];
            for a in [1, 1, -1, -1] {
                unsigned(&mut f, &k.input(60), a);
            }
            k.residue(f);
        });
        let half = g.stage("field-half", 1, |k| {
            let mut f = vec![];
            unsigned(&mut f, &k.input(60), 1);
            unsigned(&mut f, &k.input(60), -2);
            k.residue(f);
        });
        Self {
            schoolbook,
            mul_twisted,
            dot,
            add,
            half,
            canon,
        }
    }
    fn value(g: &Graph, a: &Ext) -> Slot8 {
        Slot8(from_fn(|i| g.value(&a[i])))
    }
    fn field(&self, g: &mut Graph, x: u64) -> Bits {
        let b = g.bits(x, 60);
        g.call(self.canon, b.iter().copied());
        b
    }
    fn mul(&self, g: &mut Graph, a: &Ext, b: &Ext) -> Ext {
        if is_one(a) {
            return b.clone();
        }
        if is_one(b) {
            return a.clone();
        }
        if let Some(stage) = self.schoolbook {
            let v = Self::value(g, a).mul(Self::value(g, b));
            let out = v.0.map(|x| g.bits(x, 60));
            g.call(stage, a.iter().chain(b).chain(&out).flatten().copied());
            out
        } else {
            call_slot_mul(g, &self.mul_twisted, 0, [(a, b)])
        }
    }
    fn dot(&self, g: &mut Graph, a: &Ext, b: &Ext) -> Bits {
        let v = dot_value(g, a, b);
        let out = g.bits(v, 60);
        g.call(self.dot, a.iter().chain(b).flatten().chain(&out).copied());
        out
    }
    fn plus(&self, g: &mut Graph, a: &Bits, b: &Bits, c: &Bits) -> Bits {
        let v = sub60(add60(g.value(a), g.value(b)), g.value(c));
        let out = g.bits(v, 60);
        g.call(self.add, [a, b, c, &out].into_iter().flatten().copied());
        out
    }
    fn sum(&self, g: &mut Graph, a: &Ext, b: &Ext, c: &Ext) -> Ext {
        from_fn(|i| self.plus(g, &a[i], &b[i], &c[i]))
    }
    fn halve(&self, g: &mut Graph, a: &Ext) -> Ext {
        from_fn(|i| {
            let v = mul60(g.value(&a[i]), P60.div_ceil(2));
            let out = g.bits(v, 60);
            g.call(self.half, a[i].iter().chain(&out).copied());
            out
        })
    }
    fn draw(&self, g: &mut Graph, h: &Hashes, tr: &mut Framed, tag: &[u8]) -> Result<Ext> {
        let key = tr.squeeze(g, h, tag);
        let out = h.compress(g, &key, &[], 0, 27, true);
        // This specialization accepts only first-block draws. A rejected
        // 60-bit candidate never becomes a noncanonical field element.
        let x: Ext = from_fn(|i| out[64 * i..64 * i + 60].to_vec());
        for v in &x {
            if g.value(v) >= P60 {
                return Err("Slot8 requires another XOF block".into());
            }
            g.call(self.canon, v.iter().copied());
        }
        Ok(x)
    }
}

const MASKS: usize = spliff_verify::sumcheck::MASK_RINGS;

struct Projection {
    data: Vec<Bits>,
    pads: Vec<Bits>,
    rhs: Bits,
}
fn linear_rows(
    g: &mut Graph,
    h: &Hashes,
    f: &Arithmetic,
    tr: &mut Framed,
    p: &SpliffProof,
    circuit: &DirectCircuit,
    msg: &[u32],
) -> Result<[Projection; 3]> {
    let rounds = circuit.rounds;

    let zero = scalar(0);
    let one = scalar(1);
    let gamma = f.draw(g, h, tr, b"rows")?;
    let mut point = vec![];
    let mut claim = zero.clone();
    let pair = |g: &mut Graph, tr: &mut Framed, j: usize| {
        let (a, b) = p.sumcheck_rounds[j];
        [a, b].map(|v| {
            let x = v.0.map(|a| f.field(g, a));
            let mut buf = vec![];
            for w in &x {
                buf.extend(w);
                buf.extend([0; 4]);
            }
            tr.add(3, &[], &buf);
            x
        })
    };
    for j in 0..rounds {
        let [a, b] = pair(g, tr, j);
        let x = f.draw(g, h, tr, b"quadratic")?;
        let at_one = f.sum(g, &claim, &zero, &a);
        let slope = f.sum(g, &at_one, &zero, &a);
        let second = f.sum(g, &b, &zero, &at_one);
        let second = f.sum(g, &second, &zero, &slope);
        let second = f.halve(g, &second);
        let xm = f.sum(g, &x, &zero, &one);
        let v = f.mul(g, &xm, &second);
        let v = f.sum(g, &v, &slope, &zero);
        let v = f.mul(g, &x, &v);
        claim = f.sum(g, &a, &v, &zero);
        point.push(x);
    }
    let [a, b] = pair(g, tr, rounds);
    let c = f.mul(g, &a, &b);
    let c = f.sum(g, &c, &zero, &claim);
    let mut pad = vec![];
    for (i, x) in point.iter().enumerate() {
        let two_x = f.sum(g, x, x, &zero);
        let xm = f.sum(g, x, &zero, &one);
        for mut v in [f.sum(g, &one, &zero, &two_x), f.mul(g, x, &xm)] {
            for _ in i + 1..rounds {
                v = f.halve(g, &v);
            }
            pad.push(v);
        }
    }
    // Factor the equality tensor at a low-bit boundary. As in the
    // native projector, transpose the high factor onto each mix once
    // per block. Both gamma powers and the endpoint pads are wires.
    let cube = |g: &mut Graph, xs: &[Ext]| {
        let mut eq = vec![one.clone()];
        for x in xs {
            for i in 0..eq.len() {
                let hi = f.mul(g, &eq[i], x);
                eq[i] = f.sum(g, &eq[i], &zero, &hi);
                eq.push(hi);
            }
        }
        eq
    };
    let split = (rounds / 2 + 2).min(rounds);
    let low = cube(g, &point[..split]);
    let high = cube(g, &point[split..]);
    let n = low.len();
    let endpoints = [n - 2, n - 1].map(|i| f.mul(g, high.last().unwrap(), &low[i]));
    let mut stride = one.clone();
    let weighted: Vec<_> = low
        .iter()
        .map(|x| {
            let v = f.mul(g, x, &stride);
            stride = f.mul(g, &stride, &gamma);
            v
        })
        .collect();
    let mut power = one.clone();
    let blocks = circuit.system.equations.chunks(n);
    let top: Vec<_> = high
        .iter()
        .take(blocks.len())
        .map(|x| {
            let v = f.mul(g, x, &power);
            power = f.mul(g, &power, &stride);
            v
        })
        .collect();
    let scale = g.stage("projection-scale", 4, |k| {
        let a = k.input(60);
        let b = k.input(60);
        let y = k.input(60);
        k.dot60(&[a], &[b], &y);
    });
    let scaled = |g: &mut Graph, x: &Bits, k: Bits| {
        let y = g.bits(mul60(g.value(x), g.value(&k)), 60);
        g.call(scale, [x, &k, &y].into_iter().flatten().copied());
        y
    };
    let mut result = vec![];
    for _ in 0..3 {
        let l = f.draw(g, h, tr, b"project")?;
        let r = f.draw(g, h, tr, b"project")?;
        let o = f.draw(g, h, tr, b"project")?;
        let mut data = vec![fixed(0); circuit.system.coords];
        let mut rhs = f.dot(g, &l, &a);
        for (m, v) in [(&r, &b), (&o, &c)] {
            let d = f.dot(g, m, v);
            rhs = f.plus(g, &rhs, &d, &fixed(0));
        }
        for (i, rows) in blocks.clone().enumerate() {
            let [left, right, output] =
                [(&l, &top[i]), (&r, &high[i]), (&o, &top[i])].map(|(mix, weight)| {
                    let mut rev = mix.clone();
                    rev.reverse();
                    let mut v = f.mul(g, &rev, weight);
                    v.reverse();
                    v
                });
            for (j, row) in rows.iter().enumerate() {
                let public = circuit.public[i * n + j];
                for (side, (form, mix, weight)) in [
                    (&row.0, &left, &weighted[j]),
                    (&row.1, &right, &low[j]),
                    (&row.2, &output, &weighted[j]),
                ]
                .into_iter()
                .enumerate()
                {
                    let bit = public.filter(|_| side == 2);
                    if form.is_zero() && bit.is_none() {
                        continue;
                    }
                    let w = f.dot(g, mix, weight);
                    let add = |g: &mut Graph, x: &Bits, coeff: u64| match coeff {
                        0 => x.clone(),
                        1 => f.plus(g, x, &w, &fixed(0)),
                        k if k == P60 - 1 => f.plus(g, x, &fixed(0), &w),
                        k => {
                            let v = scaled(g, &w, fixed(k));
                            f.plus(g, x, &v, &fixed(0))
                        }
                    };
                    for (at, k) in form.terms() {
                        data[at] = add(g, &data[at], k);
                    }
                    rhs = add(g, &rhs, sub60(0, form.constant));
                    if let Some(index) = bit {
                        let mut k = fixed(0);
                        k[0] = msg[index];
                        let v = scaled(g, &w, k);
                        rhs = f.plus(g, &rhs, &fixed(0), &v);
                    }
                }
            }
        }
        let neg = f.sum(g, &zero, &zero, &o);
        let mut pads = vec![];
        for (weight, mix) in pad
            .iter()
            .map(|v| (v, &neg))
            .chain([(&endpoints[0], &l), (&endpoints[1], &r)])
        {
            let mut m = mix.clone();
            m.reverse();
            let mut v = f.mul(g, &m, weight);
            v.reverse();
            pads.extend(v);
        }
        result.push(Projection { data, pads, rhs });
    }
    Ok(result.try_into().ok().unwrap())
}

impl Kernel {
    // For a biased word u = x + 2^(w-1), expand x² as
    // u² - 2^w u + 2^(2w-2). The 32-, 38- and 43-bit inputs each
    // need just three exact limb products.
    fn square(&mut self, e: &mut Form, u: &[u32], weight: i128, biased: bool) {
        let w = u.len();
        let m = w / 2;
        let (lo, hi) = u.split_at(m);
        if biased {
            unsigned(e, u, -(weight << w));
            e.push((1, weight << (2 * w - 2)));
        }
        unsigned(e, &self.mul_unsigned(lo, lo), weight);
        unsigned(e, &self.mul_unsigned(lo, hi), weight << (m + 1));
        unsigned(e, &self.mul_unsigned(hi, hi), weight << (2 * m));
    }
}
// In addition to the Rice bound, restrict z2 to 14 bins. This
// sufficient condition leaves room for rounding and wrap in pack_hint.
fn norm(g: &mut Graph, z: &[Bits], err: &[Bits], k: u32) {
    const BLOCK: usize = 16;
    let id = g.stage("norm", 1, |t| {
        let mut e = vec![];
        unsigned(&mut e, &t.input(72), 1);
        let bound = t.input(6);
        let words: [_; BLOCK] = from_fn(|_| t.signed_input(err[0].len()));
        for (x, biased) in words {
            // x = hi * 2^k + lo. Both bounds are multiples of 2^k.
            // 32*hi + popcount(lo) <= 32*B enforces the inclusive
            // upper endpoint since the low part has fewer than 32 bits.
            let (lo, hi) = x.split_at(k as usize);
            let mut lower = vec![];
            unsigned(&mut lower, &bound, 1);
            signed(&mut lower, hi, 1);
            t.nonnegative(lower, 7);
            let mut upper = vec![];
            unsigned(&mut upper, &bound, 32);
            signed(&mut upper, hi, -32);
            unsigned(&mut upper, &t.popcount(lo), -1);
            t.nonnegative(upper, 12);
            t.square(&mut e, &biased, 1, true);
        }
        unsigned(&mut e, &t.input(72), -1);
        t.zero(e);
    });
    let cap = (2 * ((z.len() + err.len()) as u128)) << (2 * k);
    let mut sum = 0u128;
    let mut prev = vec![0; 72];
    for (v, bound) in [(z, 12u32), (err, 56)] {
        assert!(v.len().is_multiple_of(BLOCK));
        for block in v.chunks_exact(BLOCK) {
            for x in block {
                let v = g.signed_value(x);
                sum += i128::from(v).pow(2) as u128;
            }
            let next = g.append((0..72).map(|i| ((sum >> i) & 1) as u8));
            g.call(
                id,
                prev.into_iter()
                    .chain((0..6).map(|i| (bound >> i) & 1))
                    .chain(block.iter().flat_map(|x| {
                        x.iter().copied().chain(std::iter::repeat_n(
                            *x.last().unwrap(),
                            err[0].len() - x.len(),
                        ))
                    }))
                    .chain(next.iter().copied()),
            );
            prev = next;
        }
    }
    let end = g.stage("norm-bound", 1, |t| {
        let mut e = vec![(1, cap as i128)];
        unsigned(&mut e, &t.input(72), -1);
        t.nonnegative(e, 72);
    });
    g.call(end, prev);
}

const QUARTER: [i64; 33] = [
    1073741824, 1072448455, 1068571464, 1062120190, 1053110176, 1041563127, 1027506862, 1010975242,
    992008094, 970651112, 946955747, 920979082, 892783698, 862437520, 830013654, 795590213,
    759250125, 721080937, 681174602, 639627258, 596538995, 552013618, 506158392, 459083786,
    410903207, 361732726, 311690799, 260897982, 209476638, 157550647, 105245103, 52686014, 0,
];
fn cos(i: usize) -> i128 {
    let j = i % 64;
    let v = if j > 32 { -QUARTER[64 - j] } else { QUARTER[j] };
    i128::from(if i % 128 >= 64 { -v } else { v })
}
fn operator(g: &mut Graph, c: &[Bits], profile: TerminalProfile) {
    // Multiplication by an odd r permutes the 64 indices modulo 64.
    // Folding indices 64..127 back negates both components. Check one
    // shared Q30 row per frequency instead of unrolling 32 copies.
    let cap = if profile == TerminalProfile::CompactZk {
        80
    } else {
        160
    };
    let bound = g.stage("challenge-margin", 1, |k| {
        let mut e = vec![(1, cap << 30)];
        for _ in 0..64 {
            let x = k.input(6);
            let neg = k.input(6);
            // A signed six-bit negation exists exactly for |x| <= 31.
            let mut pair = vec![];
            signed(&mut pair, &x, 1);
            signed(&mut pair, &neg, 1);
            k.zero(pair);
            signed(&mut e, &x, -1);
            // -|x| = -x + 2 sign(x) (lo - 32).
            unsigned(&mut e, &k.mul_unsigned(&x[..5], &x[5..]), 2);
            e.push((x[5], -64));
        }
        unsigned(&mut e, &k.input(38), -1);
        k.zero(e);
    });
    let id = g.stage("challenge-operator", 1, |k| {
        let limit = k.input(38);
        let x: [Bits; 64] = from_fn(|_| k.input(6));
        let mut slack = vec![];
        k.square(&mut slack, &limit, 1, false);
        for phase in [0, 32] {
            let mut e = vec![];
            for (i, v) in x.iter().enumerate() {
                signed(&mut e, v, cos(i + phase));
            }
            e.push((1, 1 << 42));
            let v = k.divide(e.clone(), 1, 43);
            unsigned(&mut e, &v, -1);
            k.zero(e);
            k.square(&mut slack, &v, -1, true);
        }
        k.nonnegative(slack, 76);
    });
    let mut args = vec![];
    let mut margin = (cap as u64) << 30;
    let neg: [Bits; 64] = from_fn(|i| {
        let x = (g.value(&c[i]) as i8) << 2 >> 2;
        margin -= u64::from(x.unsigned_abs());
        let n = g.bits((-x) as u64, 6);
        args.extend(&c[i]);
        args.extend(&n);
        n
    });
    let limit = g.bits(margin, 38);
    args.extend(&limit);
    g.call(bound, args);
    for r in (1..64).step_by(2) {
        let mut row = [0; 64 * 6];
        for i in 0..64 {
            let j = (i * r) % 128;
            let ix = (j % 64) * 6;
            row[ix..ix + 6].copy_from_slice(if j < 64 { &c[i] } else { &neg[i] });
        }
        g.call(id, limit.iter().chain(&row).copied());
    }
}

fn ring_transform_stage(
    g: &mut Graph,
    name: &'static str,
    bits: usize,
    is_signed: bool,
    shift: u32,
) -> usize {
    g.stage(name, 1, |k| {
        k.ring_transform(bits, is_signed, shift);
    })
}

impl Kernel {
    fn ring_transform(&mut self, bits: usize, is_signed: bool, shift: u32) {
        let a = from_fn(|_| self.input(bits));
        let b = self.ext();
        self.check_transform(&a, &b, is_signed, shift);
    }
    fn check_transform(&mut self, a: &Ext, b: &Ext, is_signed: bool, shift: u32) {
        let scale = 1u64 << shift;
        for (v, &t) in b.iter().zip(&TWISTS) {
            let mut e = vec![];
            for (j, u) in a.iter().enumerate() {
                let w = mul60(pow60(t, j as u64), scale);
                if is_signed {
                    signed(&mut e, u, codec::centered(w).into());
                } else {
                    unsigned(&mut e, u, codec::centered(w).into());
                }
            }
            unsigned(&mut e, v, -1);
            self.residue(e);
        }
    }
}

fn ring_slots(g: &mut Graph, v: &[Bits], is_signed: bool, shift: u32) -> Vec<Bits> {
    assert_eq!(v.len(), 64);
    let mut vals: Ring60 = from_fn(|i| {
        let raw = g.value(&v[i]);
        let coeff = if is_signed {
            let bits = v[i].len();
            let s = ((raw as i64) << (64 - bits)) >> (64 - bits);
            signed60(i128::from(s) << shift)
        } else {
            signed60(i128::from(raw) << shift)
        };
        coeff
    });
    transform_ring60(&mut vals, false);
    vals.into_iter().map(|x| g.bits(x, 60)).collect()
}

fn call_ring_transform(
    g: &mut Graph,
    stage: usize,
    v: &[Bits],
    is_signed: bool,
    shift: u32,
) -> Vec<Bits> {
    let w = ring_slots(g, v, is_signed, shift);
    for i in 0..8 {
        g.call(
            stage,
            [v, &w]
                .into_iter()
                .flat_map(|row| row[i..].iter().step_by(8))
                .flatten()
                .copied(),
        );
    }
    w
}

// Pointwise products are independent of the twist. Share one table
// across all eight slots, then use a small linear interpolation per twist.
struct SlotStages {
    pointwise: usize,
    fold: [usize; 8],
}

fn slot_mul_stages(g: &mut Graph) -> SlotStages {
    SlotStages {
        pointwise: g.stage("slot8-ntt16", 1, Kernel::spectrum::<1>),
        fold: TWISTS.map(|t| g.stage("slot8-fold", 1, |k| k.interpolate(t))),
    }
}

fn spectrum(a: Slot8, b: Slot8) -> [u64; 16] {
    from_fn(|i| {
        let t = pow60(ZETA16, i as u64);
        let eval = |s: Slot8| s.0.into_iter().rev().fold(0, |v, x| add60(mul60(t, v), x));
        mul60(eval(a), eval(b))
    })
}

fn call_slot_mul<const N: usize>(
    g: &mut Graph,
    stages: &SlotStages,
    s: usize,
    pairs: [(&[Bits], &[Bits]); N],
) -> Ext {
    let mut value = Slot8::ZERO;
    let mut points = [0; 16];
    for (i, (a, b)) in pairs.iter().enumerate() {
        let va = Slot8(from_fn(|j| g.value(&a[j])));
        let vb = Slot8(from_fn(|j| g.value(&b[j])));
        let va = if i == 0 { va } else { Slot8::ZERO.sub(va) };
        value = value.add(va.mul_twisted(vb, TWISTS[s]));
        for (p, v) in points.iter_mut().zip(spectrum(va, vb)) {
            *p = add60(*p, v);
        }
    }
    let out = value.0.map(|x| g.bits(x, 60));
    let points = points.map(|x| g.bits(x, 60));
    let inputs = pairs.into_iter().flat_map(|(a, b)| a.iter().chain(b));
    g.call(stages.pointwise, inputs.chain(&points).flatten().copied());
    g.call(stages.fold[s], points.iter().chain(&out).flatten().copied());
    out
}

// The reversed pad has the form b0 + b4 X^4. For each coefficient
// pair a0 + a4 X^4 and X^8 = t, sum the four products with three
// dot products U=<a0,b0>, V=<a4,b4>, W=<a0+a4,b0+b4>. The two
// output coordinates are U+tV and W-U-V.
struct PadProducts {
    fold: usize,
    inputs: Vec<[Vec<Bits>; 3]>,
}

impl PadProducts {
    fn new(g: &mut Graph, f: &Arithmetic, slots: &[Vec<Bits>]) -> Self {
        let fold = g.stage("pad-fold", 1, |k| {
            for t in TWISTS {
                let [u, v, w, lo, hi] = from_fn(|_| k.input(60));
                let mut low = vec![];
                unsigned(&mut low, &u, 1);
                unsigned(&mut low, &v, codec::centered(t).into());
                unsigned(&mut low, &lo, -1);
                k.residue(low);
                let mut high = vec![];
                for (x, a) in [(&w, 1), (&u, -1), (&v, -1), (&hi, -1)] {
                    unsigned(&mut high, x, a);
                }
                k.residue(high);
            }
        });
        let inputs = (0..64)
            .filter(|i| i % 8 < 4)
            .map(|i| {
                let lo: Vec<_> = slots.iter().map(|v| v[i].clone()).collect();
                let hi: Vec<_> = slots.iter().map(|v| v[i + 4].clone()).collect();
                let sum = lo
                    .iter()
                    .zip(&hi)
                    .map(|(a, b)| f.plus(g, a, b, &fixed(0)))
                    .collect();
                [lo, hi, sum]
            })
            .collect();
        Self { fold, inputs }
    }

    fn apply(&self, g: &mut Graph, f: &Arithmetic, rev: &[([Bits; 8], [Bits; 8])]) -> Vec<Bits> {
        let mut result = vec![vec![]; 64];
        let mut folds: [Bits; 4] = from_fn(|_| vec![]);
        for (s, t) in TWISTS.into_iter().enumerate() {
            let lo: Vec<_> = rev.iter().map(|p| p.0[s].clone()).collect();
            let hi: Vec<_> = rev.iter().map(|p| p.1[s].clone()).collect();
            let sum: Vec<_> = lo
                .iter()
                .zip(&hi)
                .map(|(a, b)| f.plus(g, a, b, &fixed(0)))
                .collect();
            let rhs = [lo, hi, sum];
            for (j, args) in folds.iter_mut().enumerate() {
                let i = 8 * s + j;
                let [u, v, w] = from_fn(|r: usize| {
                    let a = &self.inputs[4 * s + j][r];
                    let b = &rhs[r];
                    let mut out = fixed(0);
                    for (x, y) in a.chunks(8).zip(b.chunks(8)) {
                        let padded =
                            |v: &[Bits]| from_fn(|i| v.get(i).cloned().unwrap_or_else(|| fixed(0)));
                        let d = f.dot(g, &padded(x), &padded(y));
                        out = f.plus(g, &out, &d, &fixed(0));
                    }
                    let val = g.value(&out);
                    args.extend(&out);
                    val
                });
                result[i] = g.bits(add60(u, mul60(t, v)), 60);
                result[i + 4] = g.bits(sub60(sub60(w, u), v), 60);
                args.extend(&result[i]);
                args.extend(&result[i + 4]);
            }
        }
        for args in folds {
            g.call(self.fold, args);
        }
        result
    }
}

fn tie_image(
    g: &mut Graph,
    f: &Arithmetic,
    proj: &[Projection; 3],
    z: &[Bits],
    z_slots: &[Bits],
    c_slots: &[Bits],
    ties: &[Bits],
) -> Vec<Bits> {
    let constants = g.stage("tie-constants", 1, |k| {
        let mut eq = vec![];
        for _ in 0..8 {
            unsigned(&mut eq, &k.input(60), 1);
        }
        unsigned(&mut eq, &k.input(60), -8);
        k.residue(eq);
    });
    let tr_u60 = ring_transform_stage(g, "tie-tr-u60", 60, false, 0);
    // Adjacent radix-2^15 rotations share three coefficients. Only
    // the final window wraps in X^64 + 1, with fixed negative weights.
    const WINDOW: usize = 8;
    let pack = [false, true].map(|last| {
        g.stage("libra-digits", 1, |k| {
            let x: [Bits; WINDOW + 3] = from_fn(|_| k.input(32));
            for i in 0..WINDOW {
                let mut e = vec![];
                for j in 0..4 {
                    let sign = if last && i + j >= WINDOW { -1 } else { 1 };
                    signed(&mut e, &x[i + j], sign << (15 * j));
                }
                unsigned(&mut e, &k.input(60), -1);
                k.residue(e);
            }
        })
    });
    let width = proj[0].data.len().div_ceil(64);
    let pad_count = proj[0].pads.len() / 16;
    let mut combined = Vec::with_capacity(pad_count * 64);
    for ring in z[(width + MASKS) * 64..(width + MASKS + pad_count) * 64].chunks_exact(64) {
        for start in (0..64).step_by(WINDOW) {
            let mut args = Vec::with_capacity((WINDOW + 3) * 32 + WINDOW * 60);
            for i in start..start + WINDOW + 3 {
                args.extend(&ring[i % 64]);
            }
            for i in start..start + WINDOW {
                let mut sum = 0i128;
                for j in 0..4 {
                    let x = g.value(&ring[(i + j) % 64]) as i32 as i128;
                    sum += (if i + j >= 64 { -x } else { x }) << (15 * j);
                }
                let w = g.bits(signed60(sum), 60);
                args.extend(&w);
                combined.push(w);
            }
            g.call(pack[usize::from(start + WINDOW == 64)], args);
        }
    }
    let combined_slots: Vec<Vec<Bits>> = (0..pad_count)
        .map(|p| call_ring_transform(g, tr_u60, &combined[p * 64..(p + 1) * 64], false, 0))
        .collect();
    // Negated-index linear transforms for data_rev and pad_rev.
    let mask_stage = g.stage("tie-mask-tr", 1, |k| {
        let a: [[Bits; 8]; 4] = from_fn(|_| from_fn(|_| k.input(32)));
        let b = k.ext();
        for (v, &t) in b.iter().zip(&TWISTS) {
            let mut e = vec![];
            for d in 0..4 {
                let scale = 1u64 << (15 * d);
                for j in 0..8 {
                    let w = mul60(pow60(t, j as u64), scale);
                    signed(&mut e, &a[d][j], codec::centered(w).into());
                }
            }
            unsigned(&mut e, v, -1);
            k.residue(e);
        }
    });
    let pad_rev_stage = g.stage("tie-pad-rev", 1, |k| {
        let a: [Bits; 16] = from_fn(|_| k.input(60));
        let out0 = k.ext();
        let out4 = k.ext();
        for (s, &t) in TWISTS.iter().enumerate() {
            let mut e0 = vec![];
            unsigned(&mut e0, &a[0], 1);
            for j in 1..8 {
                let w = sub60(0, pow60(t, j as u64));
                unsigned(&mut e0, &a[2 * (8 - j)], codec::centered(w).into());
            }
            unsigned(&mut e0, &out0[s], -1);
            k.residue(e0);

            let mut e4 = vec![];
            for j in 0..8 {
                let w = sub60(0, pow60(t, j as u64));
                unsigned(&mut e4, &a[15 - 2 * j], codec::centered(w).into());
            }
            unsigned(&mut e4, &out4[s], -1);
            k.residue(e4);
        }
    });
    let pads = PadProducts::new(g, f, &combined_slots);
    let combine_stage = g.stage("tie-combine", 2, |k| {
        let mut e = vec![];
        unsigned(&mut e, &k.input(60), 1); // mask
        unsigned(&mut e, &k.input(60), 1); // z0 * data_rev - c * ties
        unsigned(&mut e, &k.input(60), 1); // sum of pad products
        unsigned(&mut e, &k.input(60), -1); // - out
        k.residue(e);
    });
    let mul_stages = SlotStages {
        pointwise: g.stage("tie-ntt16", 1, Kernel::spectrum::<2>),
        fold: f.mul_twisted.fold,
    };

    let zero60 = fixed(0);
    let mut result = vec![];
    for (r, row) in proj.iter().enumerate() {
        let ring = &ties[64 * r..64 * r + 64];
        let mut args: Bits = ring.iter().step_by(8).flatten().copied().collect();
        args.extend(&row.rhs);
        g.call(constants, args);

        // 1. mask_slots[r] = transform(sum_{d=0..4} z[(1+4r+d)*64..] << (15*d))
        let mut mask_vals: Ring60 = from_fn(|i| {
            let mut sum = 0i128;
            for d in 0..4 {
                let v = g.value(&z[(width + 4 * r + d) * 64 + i]) as i32 as i128;
                sum += v << (15 * d);
            }
            signed60(sum)
        });
        transform_ring60(&mut mask_vals, false);
        let mask_slots: Vec<Bits> = mask_vals.into_iter().map(|x| g.bits(x, 60)).collect();
        for i in 0..8 {
            let mut args = vec![];
            for d in 0..4 {
                for j in (i..64).step_by(8) {
                    args.extend(&z[(width + 4 * r + d) * 64 + j]);
                }
            }
            for j in (i..64).step_by(8) {
                args.extend(&mask_slots[j]);
            }
            g.call(mask_stage, args);
        }

        // adjoint_ring([a0,...]) = transform(a0 - sum_j a_j X^(64-j)).
        let data_slots: Vec<_> = row
            .data
            .chunks(64)
            .map(|chunk| {
                let mut rev = vec![zero60.clone(); 64];
                rev[0] = chunk[0].clone();
                for (j, x) in chunk.iter().enumerate().skip(1) {
                    rev[64 - j] = f.plus(g, &zero60, &zero60, x);
                }
                call_ring_transform(g, tr_u60, &rev, false, 0)
            })
            .collect();

        // 3. pad_rev_slots[p]: only coeff 0 and coeff 4 nonzero per slot s
        let pad_rev: Vec<([Bits; 8], [Bits; 8])> = (0..pad_count)
            .map(|p| {
                let a = &row.pads[p * 16..(p + 1) * 16];
                let out0: [Bits; 8] = from_fn(|s| {
                    let t = TWISTS[s];
                    let mut v = g.value(&a[0]);
                    for j in 1..8 {
                        let w = sub60(0, pow60(t, j as u64));
                        v = add60(v, mul60(g.value(&a[2 * (8 - j)]), w));
                    }
                    g.bits(v, 60)
                });
                let out4: [Bits; 8] = from_fn(|s| {
                    let t = TWISTS[s];
                    let mut v = 0u64;
                    for j in 0..8 {
                        let w = sub60(0, pow60(t, j as u64));
                        v = add60(v, mul60(g.value(&a[15 - 2 * j]), w));
                    }
                    g.bits(v, 60)
                });
                let mut args = Vec::new();
                for x in a {
                    args.extend(x);
                }
                for x in out0.iter().chain(&out4) {
                    args.extend(x);
                }
                g.call(pad_rev_stage, args);
                (out0, out4)
            })
            .collect();

        let t_pads = pads.apply(g, f, &pad_rev);
        for s in 0..8 {
            let slot = 8 * s..8 * (s + 1);
            let mut delta = call_slot_mul(
                g,
                &mul_stages,
                s,
                [
                    (&z_slots[slot.clone()], &data_slots[0][slot.clone()]),
                    (&c_slots[slot.clone()], &ring[slot.clone()]),
                ],
            );
            for (zs, ds) in z_slots.chunks_exact(64).zip(&data_slots).skip(1) {
                let v = call_slot_mul(
                    g,
                    &f.mul_twisted,
                    s,
                    [(&zs[slot.clone()], &ds[slot.clone()])],
                );
                delta = f.sum(g, &delta, &v, &scalar(0));
            }
            for (j, d) in slot.zip(&delta) {
                let (m, pad) = (&mask_slots[j], &t_pads[j]);
                let val = add60(add60(g.value(m), g.value(d)), g.value(pad));
                let out = f.field(g, val);
                g.call(
                    combine_stage,
                    [m, d, pad, &out].into_iter().flatten().copied(),
                );
                result.push(out);
            }
        }
    }
    result
}

#[derive(Clone)]
pub struct Child<S = [u8; 1]> {
    pub statement: S,
    pub proof: Vec<u8>,
}

/// A minimal direct relation with one public bit, one private bit and
/// one multiplication. The high seven statement bits are a context tag.
pub fn child_relation() -> SrelBundle {
    let mut t = public_table("product", 1, 1);
    t.constraints.push(SparseRow::product(vec![(1, 1)], 2, 3));
    let mut s = Witness::new("product", &[]).srel;
    s.tables.push(t);
    s
}

/// One freshly randomized SPLF60 leaf receipt. Its statement byte is
/// `2 * context + 1` for a seven-bit context.
pub fn leaf(engine: &dyn FusedTableEngine, context: u8, profile: TerminalProfile) -> Result<Child> {
    leaf_with_privacy(engine, context, profile, PrivacyMode::default())
}

/// Generate a leaf using the caller's local privacy policy.
pub fn leaf_with_privacy(
    engine: &dyn FusedTableEngine,
    context: u8,
    profile: TerminalProfile,
    privacy: PrivacyMode,
) -> Result<Child> {
    dimensions(1, profile)?;
    if context > 127 {
        return Err("a leaf context has seven bits".into());
    }
    let source = Inputs {
        rows: 1,
        width: 1,
        write: |_, r: &mut Row| r.put(1, 1),
    };
    let input = PublicRows {
        source,
        words: vec![1],
        period: 1,
        width: 1,
    };
    let statement = [2 * context + 1];
    let proof = try_prove_relation_with_profile(
        engine,
        &child_relation(),
        &statement,
        &[&input],
        privacy,
        profile,
    )
    .map_err(|e| format!("child {context} failed: {e:?}"))?;
    Ok(Child { statement, proof })
}

/// Generate independently randomized SPLF60 leaf receipts in tag order.
pub fn batch(
    engine: &dyn FusedTableEngine,
    count: usize,
    profile: TerminalProfile,
) -> Result<Vec<Child>> {
    batch_with_privacy(engine, count, profile, PrivacyMode::default())
}

/// Generate all child proofs with the same local privacy policy as the parent.
pub fn batch_with_privacy(
    engine: &dyn FusedTableEngine,
    count: usize,
    profile: TerminalProfile,
    privacy: PrivacyMode,
) -> Result<Vec<Child>> {
    dimensions(count, profile)?;
    (0..count)
        .map(|i| leaf_with_privacy(engine, i as u8, profile, privacy))
        .collect()
}

fn graph(
    g: &mut Graph,
    p: &SpliffProof,
    stmt: &[u8],
    circuit: &DirectCircuit,
    prev: [u8; 32],
    mut step: Option<&mut split::Step>,
) -> Result<(Bits, Bits)> {
    let profile = p.profile;
    let rank = profile.rank();
    let cols = circuit.columns();
    let key = circuit.key.as_slice();
    let k = profile.rice(1);
    let h = Hashes::new(g);
    let f = Arithmetic::new(g);
    let initial = g.data(&prev);
    let msg = g.data(stmt);
    let statement = h.hash(g, &msg);

    let mut tr = Framed::new(&BEGIN_DOMAIN, bytes(&p.vk_digest));
    tr.add(1, b"profile", &bytes(&[profile as u8, 1]));
    tr.add(1, b"statement", &statement);
    for x in [1, 0, circuit.rows as u64, 1, 1] {
        tr.number(x);
    }
    tr.add(1, b"stage1", &[0; 256]);
    let roots: Vec<_> = p
        .root_commitment
        .iter()
        .flatten()
        .map(|&x| g.bits(x, 42))
        .collect();
    tr.rings(b"root", &roots);
    circuit.bind(g, &msg, &roots, &mut tr);
    let proj = match &mut step {
        Some(s) => s.project(g, &h, &statement, &mut tr, p, circuit, &msg)?,
        None => linear_rows(g, &h, &f, &mut tr, p, circuit, &msg)?,
    };
    let ties: Vec<_> = p
        .linear_tie_rings
        .iter()
        .flatten()
        .map(|&x| f.field(g, x))
        .collect();
    tr.rings(b"linear", &ties);
    let anchor = tr.squeeze(g, &h, b"terminal");
    let response = &p.rice_response;
    let (lifts, rest) = response.split_at_checked(32).ok_or("lift")?;
    let (hint, rest) = codec::split_hint(rest, rank).ok_or("carry hint")?;
    // Leave the infinity and norm inequalities to the matrix as well.
    let z =
        codec::rice_unpack(rest, cols * 64, k, i32::MAX.into(), u128::MAX).ok_or("Rice code")?;
    let digest = g.data(&p.schnorr_digest);
    let lift = g.data(lifts);
    let c: Vec<_> = (0..64)
        .map(|i| [&digest[2 * i..2 * i + 2], &lift[4 * i..4 * i + 4]].concat())
        .collect();
    let cs = slots60(&from_fn::<_, 64, _>(|i| {
        ((g.value(&c[i]) as i8) << 2 >> 2) as i64
    }));
    let zs: Vec<_> = z.chunks_exact(64).map(slots60).collect();
    let roots_expanded: Vec<_> = p.root_commitment.iter().map(codec::expand_root).collect();
    let mut base =
        terminal::hint_base(key, &zs, &roots_expanded, &cs).ok_or("terminal image dimensions")?;
    let old = base.clone();
    codec::use_hint(&mut base, hint, k + 2).ok_or("noncanonical hint")?;
    let z: Vec<_> = z.into_iter().map(|x| g.bits(x as u64, 32)).collect();
    // 56 * 2^26 needs a 33-bit signed residual in the statistical profiles.
    let err_bits = if k == 26 { 33 } else { 32 };
    let err: Vec<_> = old
        .iter()
        .flatten()
        .zip(base.iter().flatten())
        .map(|(&x, &y)| g.bits(codec::centered(sub60(y << (k + 2), x)) as u64, err_bits))
        .collect();
    let high: Vec<_> = base
        .iter()
        .flatten()
        .map(|&x| g.bits(x, (58 - k) as usize))
        .collect();
    operator(g, &c, profile);
    norm(g, &z, &err, k);
    let (image, z_slots) = lattice(g, profile, key, &z, &err);
    let batch = match step {
        Some(s) => {
            let joint = s.finish(g, &h, p, &z, &err);
            h.short_hash(g, &[initial.clone(), joint].concat())
        }
        None => h.short_hash(g, &[initial.clone(), statement].concat()),
    };
    lattice::nonce(g, &c, &roots, &high, &image, k + 2);
    let tr_c = ring_transform_stage(g, "ring-tr-s6", 6, true, 0);
    let c_slots = call_ring_transform(g, tr_c, &c, true, 0);
    let tie = tie_image(g, &f, &proj, &z, &z_slots, &c_slots, &ties);
    let mut nonce = Framed::new(&NONCE_DOMAIN, anchor);
    nonce.rings(b"schnorr-high", &high);
    nonce.rings(b"schnorr-tie", &tie);
    let d = nonce.squeeze(g, &h, b"challenge");
    let check = g.stage("digest", 1, |k| {
        // Loaded verbatim from Spliff.Recursion.Direct.digestBundle.
        let raw = include_bytes!("../../../srel/direct-digest.srel");
        let mut bundle = SrelBundle::decode(raw).expect("Lean digest table");
        k.spec = bundle.tables.remove(0);
        k.inputs = (2..514).collect();
    });
    g.call(check, [d, digest].concat());
    Ok((initial, batch))
}

/// Ordered chain H(previous || H(statement)), starting at 32 zero bytes.
pub fn statements_digest<S: AsRef<[u8]>>(children: &[Child<S>]) -> [u8; 32] {
    children.iter().fold([0; 32], |prev, c| {
        wire::combine(prev, *blake3::hash(c.statement.as_ref()).as_bytes())
    })
}

fn dimensions(count: usize, profile: TerminalProfile) -> Result<()> {
    if !(1..=64).contains(&count) || profile == TerminalProfile::CoSpliffZk {
        return Err("expected 1..=64 children and an ordinary direct profile".into());
    }
    Ok(())
}

/// Generate the verifier's relation without access to any child data.
/// The zero-filled assignments only determine allocation and wiring.
/// No proof generation, proof parsing or native acceptance is involved.
pub fn relation(n: usize, profile: TerminalProfile, product: SlotProduct) -> Result<SrelBundle> {
    DirectCircuit::product(profile)?.relation(n, product)
}

/// Convenience entry point for the product fixture.
pub fn aggregate_proofs(
    children: &[Child],
    profile: TerminalProfile,
    product: SlotProduct,
) -> Result<Witness> {
    DirectCircuit::product(profile)?.aggregate(children, product)
}

#[cfg(test)]
fn compile(children: &[Child], profile: TerminalProfile, product: SlotProduct) -> Result<Witness> {
    DirectCircuit::product(profile)?.compile(children, product, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spliff_cpu::CpuEngine;
    use spliff_prover::ProveError;

    pub(super) fn profile_stages(w: &Witness, stages: &[EmittedStage]) {
        let mut part = Witness::new("", &[]).srel;
        let base = part.encode().len();
        let bindings = &w.srel.hotwire.as_ref().unwrap().bindings;
        let mut total = 0;
        let mut ands = 0;
        let mut size = 0;
        eprintln!("stage,calls,lanes,rows,width,wires,products,links,bytes,max_l1,forward_ands,affine_bits");
        for (i, (table, stream)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
            let (calls, lanes) = stages.get(i).map_or((1, 1), |s| (s.num_calls, s.lanes));
            let rows = stream.total_rows();
            let wires = rows * u64::from(table.num_wires);
            let gates = rows
                * table
                    .constraints
                    .iter()
                    .filter(|r| r.mul_pair.is_some())
                    .count() as u64;
            let executed = rows
                * table
                    .forward_schedule
                    .iter()
                    .filter(|op| matches!(op, BitSliceOp::And { .. }))
                    .count() as u64;
            let affine = rows
                * table
                    .constraints
                    .iter()
                    .filter(|r| r.is_affine_bit())
                    .count() as u64;
            let max = table
                .constraints
                .iter()
                .map(|r| r.coefficients().map(|(_, k)| k.unsigned_abs()).sum::<u64>())
                .max()
                .unwrap_or(0);
            let mut links = 0;
            let mut bytes = 0;
            for b in bindings {
                let (dst, len) = match b {
                    WireLink::Copy(_, p, _) => (p.0, 23),
                    WireLink::Pin(p, _, _) => (p.0, 20),
                    WireLink::CopyStride(_, p, ..) => (p.0, 33),
                    WireLink::PinStride(p, ..) => (p.0, 26),
                    WireLink::Product { table, .. } => (*table, 17),
                    _ => unreachable!(),
                };
                if dst as usize == i {
                    links += 1;
                    bytes += len;
                }
            }
            part.tables.push(table.clone());
            part.shout_roms = w
                .srel
                .shout_roms
                .iter()
                .filter(|r| r.reader_table as usize == i)
                .cloned()
                .collect();
            bytes += part.encode().len() - base;
            part.tables.clear();
            total += wires;
            ands += gates;
            size += bytes;
            eprintln!(
                "{},{calls},{lanes},{rows},{},{wires},{gates},{links},{bytes},{max},{executed},{affine}",
                table.name, table.num_wires
            );
        }
        let len = w.srel.encode().len();
        eprintln!(
            "total {total} wires, {ands} ANDs, {} links, {len} bytes ({} framing)",
            bindings.len(),
            len - size
        );
    }

    // Compiled keys hold sparse rows and forward schedules. Keep the peak
    // independent of the test runner's parallelism.
    static MEMORY: std::sync::Mutex<()> = std::sync::Mutex::new(());
    pub(super) fn lock() -> std::sync::MutexGuard<'static, ()> {
        MEMORY.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn leaves(n: usize, profile: TerminalProfile) -> Result<(VerifierKey, Vec<Child>)> {
        let children = batch(&CpuEngine::new(), n, profile)?;
        let vk = VerifierKey::from_srel(child_relation());
        for c in &children {
            assert!(vk.verify_with_profile(&c.statement, &c.proof, profile));
        }
        Ok((vk, children))
    }

    #[test]
    fn packed_hints_match_unaligned_slices_and_clear_padding() {
        let input = Hints {
            rows: 97,
            words: Zeroizing::new(vec![0x13579bdf, 0x89abcdef, 0xfedcba98, 1, 2, 3, 4, 0]),
        };
        for (start, n) in [(0, 97usize), (0, 32), (3, 65), (31, 66), (65, 32), (97, 0)] {
            let pitch = n.div_ceil(32);
            let mut actual = vec![!0; 2 * pitch + 3];
            let mut expected = vec![0; actual.len()];
            let mut public = [!0; 2];
            input.fill_batch(start as u64, n, &mut public, &mut actual);
            for p in 0..2 {
                for i in 0..n {
                    let j = start + i;
                    let bit = (input.words[4 * p + j / 32] >> (j % 32)) & 1;
                    expected[p * pitch + i / 32] |= bit << (i % 32);
                }
            }
            assert_eq!(actual, expected);
            assert_eq!(public, [0; 2]);
        }
    }

    #[test]
    fn operator_rows_match_q30_at_every_odd_frequency() {
        for c in [
            [0i8; 64],
            [31; 64],
            [-32; 64],
            from_fn(|i| ((i * 47 + 11) % 63) as i8 - 31),
        ] {
            let mut g = Graph::new(true, SlotProduct::Ntt16);
            let bits = c.map(|x| g.bits(x as u64, 6));
            operator(&mut g, &bits, TerminalProfile::CompactZk);
            let rows = g.stages[1].calls.chunks_exact(38 + 64 * 6);
            for (row, r) in rows.zip((1..64).step_by(2)) {
                for phase in [0, 32] {
                    let want: i128 = c
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| i128::from(x) * cos(r * i + phase))
                        .sum();
                    let got: i128 = row[38..]
                        .chunks_exact(6)
                        .enumerate()
                        .map(|(j, b)| {
                            let x = (g.value(b) as i8) << 2 >> 2;
                            i128::from(x) * cos(j + phase)
                        })
                        .sum();
                    if !c.contains(&-32) {
                        assert_eq!(got, want);
                    }
                }
            }
            let mut w = Witness::new("operator-test", &[]);
            let assignments = Assignments::Private(vec![g.values]);
            for stage in g.stages {
                stage.emit(&mut w, &assignments);
            }
            let valid = w.srel.tables.iter().enumerate().all(|(i, t)| {
                (0..w.streams()[i].total_rows()).all(|row| {
                    let mut hints = vec![0; t.num_hints as usize];
                    w.streams()[i].fill_batch(row, 1, &mut [], &mut hints);
                    let bits: Vec<_> = hints.iter().map(|&x| x == 1).collect();
                    t.checked_row(&[], &bits).is_some()
                })
            });
            assert_eq!(
                valid,
                !c.contains(&-32) && terminal::compact_operator_bound(&c)
            );
        }
    }

    pub(super) fn product_links_hold(row: &[bool], table: u16, links: &[WireLink]) -> bool {
        let read = |start: u32, n: u8| {
            (0..usize::from(n)).fold(0u64, |v, i| v | (u64::from(row[start as usize + i]) << i))
        };
        links.iter().all(|&link| match link {
            WireLink::Product {
                table: t,
                a,
                b,
                out,
                a_bits,
                b_bits,
            } if t == table => read(a, a_bits) * read(b, b_bits) == read(out, a_bits + b_bits),
            _ => true,
        })
    }

    #[test]
    fn packed_limb_reads_are_little_endian() {
        for width in 1..=60 {
            for value in [0, -1, 0x0123_4567_89ab_cdef, -0x5555_5555_5555_5555] {
                let mut bits = [1; 67];
                write_bits(&mut bits, 3, width, value);
                let expected = (value as u64) & ((1 << width) - 1);
                assert_eq!(read_bits(&bits, 3, width as u8), expected);
            }
        }
    }

    #[test]
    fn canonical_edges() {
        let mut g = Graph::new(true, SlotProduct::Ntt16);
        let id = g.stage("canonical", 1, |k| {
            let word = k.input(60);
            k.canonical(&word);
        });
        let cases = [0, P60 - 1, P60, P60 + 397, (1 << 60) - 1];
        for x in cases {
            let b = g.bits(x, 60);
            g.call(id, b);
        }
        let mut w = Witness::new("canonical", &[]);
        g.stages
            .pop()
            .unwrap()
            .emit(&mut w, &Assignments::Private(vec![g.values]));
        let t = &w.srel.tables[0];
        for (i, x) in cases.into_iter().enumerate() {
            let mut h = vec![0; t.num_hints as usize];
            w.streams()[0].fill_batch(i as u64, 1, &mut [], &mut h);
            let bits: Vec<_> = h.into_iter().map(|v| v == 1).collect();
            assert_eq!(t.checked_row(&[], &bits).is_some(), x < P60);
        }
    }

    #[test]
    fn scalar_dot60_checks_both_edges_and_quotient() {
        let mut g = Graph::new(true, SlotProduct::Ntt16);
        let id = g.stage("scalar", 1, |k| {
            let (x, y, z) = (k.input(60), k.input(60), k.input(60));
            k.dot60(&[x], &[y], &z);
        });
        let spec = &g.stages[id].k.spec;
        assert!(spec.num_wires < 570);
        assert_eq!(
            spec.constraints
                .iter()
                .filter(|r| r.mul_pair.is_some())
                .count(),
            0
        );
        assert_eq!(g.stages[id].k.products.len(), 6);
        let max = (1 << 60) - 1;
        for (x, y) in [(0, max), (P60 - 1, P60 - 1), (max, max), (P60, 1)] {
            let z = (u128::from(x) * u128::from(y) % u128::from(P60)) as u64;
            let args: Bits = [x, y, z].into_iter().flat_map(|w| g.bits(w, 60)).collect();
            g.call(id, args);
        }
        let mut w = Witness::new("scalar", &[]);
        g.stages
            .pop()
            .unwrap()
            .emit(&mut w, &Assignments::Private(vec![g.values]));
        let t = &w.srel.tables[0];
        let links = &w.srel.hotwire.as_ref().unwrap().bindings;
        for r in 0..4 {
            let row = crate::tests::check_row(&w, 0, r);
            assert!(product_links_hold(&row, 0, links));
            let mut h = vec![0; t.num_hints as usize];
            w.streams()[0].fill_batch(r, 1, &mut [], &mut h);
            let mut b: Vec<_> = h.into_iter().map(|x| x == 1).collect();
            for j in [120, 179, 180, 240] {
                b[j] = !b[j];
                assert!(t.checked_row(&[], &b).is_none());
                b[j] = !b[j];
            }
            // Flipping an operand bit without updating product hints breaks WireLink::Product.
            let mut bad_row = row;
            bad_row[2] = !bad_row[2];
            assert!(!product_links_hold(&bad_row, 0, links));
        }
    }

    #[test]
    fn slot_ntt16_matches_all_twists() {
        let _lock = lock();
        let mut rng = blake3::Hasher::new_derive_key("spliff/slot-circuit/test").finalize_xof();
        let mut draw = || {
            Slot8(from_fn(|_| {
                let mut b = [0; 8];
                rng.fill(&mut b);
                u64::from_le_bytes(b) % P60
            }))
        };
        for twist in TWISTS {
            let mut g = Graph::new(true, SlotProduct::Ntt16);
            let stage = g.stage("slot8-ntt16", 1, |k| {
                k.spectrum::<1>();
                let outputs = k.inputs[16 * 60..].to_vec();
                let start = k.inputs.len();
                k.interpolate(twist);
                let inputs = k.inputs[start..start + 16 * 60].to_vec();
                k.equal(&outputs, &inputs);
            });
            let k = &g.stages[stage].k;
            assert_eq!(
                k.spec
                    .constraints
                    .iter()
                    .filter(|r| r.mul_pair.is_some())
                    .count(),
                0
            );
            assert_eq!(k.products.len(), 16 * 6);
            let high = Slot8([0, 0, 0, 0, 0, 0, 0, P60 - 1]);
            for (i, (a, b)) in [
                (high, high),
                (Slot8([P60 - 1; 8]), Slot8([P60 - 1; 8])),
                (Slot8::ZERO, draw()),
                (draw(), draw()),
                (high, high),
            ]
            .into_iter()
            .enumerate()
            {
                let mut y = a.mul_twisted(b, twist);
                if i == 4 {
                    y.0[6] = add60(y.0[6], 1);
                }
                let points = spectrum(a, b);
                let args: Bits =
                    a.0.into_iter()
                        .chain(b.0)
                        .chain(points)
                        .chain(points)
                        .chain(y.0)
                        .flat_map(|x| g.bits(x, 60))
                        .collect();
                g.call(stage, args);
            }
            let mut w = Witness::new("test-slot", &[]);
            g.stages
                .pop()
                .unwrap()
                .emit(&mut w, &Assignments::Private(vec![g.values]));
            let links = &w.srel.hotwire.as_ref().unwrap().bindings;
            for i in 0..4 {
                let row = crate::tests::check_row(&w, 0, i);
                assert!(product_links_hold(&row, 0, links));
            }
            let t = &w.srel.tables[0];
            let mut h = vec![0; t.num_hints as usize];
            w.streams()[0].fill_batch(4, 1, &mut [], &mut h);
            let hints: Vec<_> = h.into_iter().map(|x| x == 1).collect();
            assert!(t.checked_row(&[], &hints).is_none());
        }
    }

    pub(super) fn check_witness_and_bindings(w: &Witness) -> u64 {
        let streams = w.streams();
        use rayon::prelude::*;
        let all_rows: Vec<Vec<Vec<bool>>> = w
            .srel
            .tables
            .par_iter()
            .zip(&streams)
            .map(|(t, stream)| {
                let n = stream.total_rows() as usize;
                let mut hints = vec![!0; n.div_ceil(32) * t.num_hints as usize];
                let mut public = vec![!0; n * t.public_ties.div_ceil(32) as usize];
                stream.fill_batch(0, n, &mut public, &mut hints);
                let mut eval = t.row_evaluator().expect("valid schedule");
                (0..n)
                    .map(|j| {
                        eval.evaluate_packed(&public, &hints, n, j)
                            .unwrap_or_else(|| panic!("{} row {j}", t.name))
                            .to_vec()
                    })
                    .collect()
            })
            .collect();
        let wires = w
            .srel
            .tables
            .iter()
            .zip(&streams)
            .map(|(t, stream)| u64::from(t.num_wires) * stream.total_rows())
            .sum();
        let hw = w.srel.hotwire.as_ref().unwrap();
        for link in hw.bindings.iter().flat_map(|b| {
            (0..b.repetitions()).map(|i| b.instance(i).expect("valid link repetition"))
        }) {
            match link {
                WireLink::Copy(Port(t1, r1, w1), Port(t2, r2, w2), n) => {
                    let a =
                        &all_rows[t1 as usize][r1 as usize][w1 as usize..w1 as usize + n as usize];
                    let b =
                        &all_rows[t2 as usize][r2 as usize][w2 as usize..w2 as usize + n as usize];
                    assert_eq!(
                        a, b,
                        "WireLink::Copy mismatch ({t1},{r1},{w1}) -> ({t2},{r2},{w2}) len={n}"
                    );
                }
                WireLink::Pin(Port(t, r, w0), n, v) => {
                    let row = &all_rows[t as usize][r as usize];
                    for b in 0..usize::from(n) {
                        assert_eq!(
                            row[w0 as usize + b],
                            ((v >> b) & 1) != 0,
                            "WireLink::Pin mismatch ({t},{r},{w0})+{b}"
                        );
                    }
                }
                WireLink::Product {
                    table,
                    a,
                    b,
                    out,
                    a_bits,
                    b_bits,
                } => {
                    let read = |row: &[bool], start: u32, n: u8| {
                        (0..usize::from(n))
                            .fold(0u64, |v, i| v | (u64::from(row[start as usize + i]) << i))
                    };
                    for (r, row) in all_rows[table as usize].iter().enumerate() {
                        assert_eq!(
                            read(row, a, a_bits) * read(row, b, b_bits),
                            read(row, out, a_bits + b_bits),
                            "WireLink::Product mismatch table={table} row={r} ({a}:{a_bits} * {b}:{b_bits} != {out})"
                        );
                    }
                }
                _ => panic!("unexpected WireLink variant"),
            }
        }
        wires
    }

    #[test]
    fn direct() -> Result<()> {
        let _lock = lock();
        let profile = TerminalProfile::ZeroAbortZk;
        let (vk, mut children) = leaves(2, profile)?;
        let w = aggregate_proofs(&children, profile, SlotProduct::Ntt16)?;
        assert_eq!(
            w.statement[..64],
            [vk.vk_digest, statements_digest(&children)].concat()
        );
        children.swap(0, 1);
        assert_ne!(&w.statement[32..64], statements_digest(&children));
        let wires = check_witness_and_bindings(&w);
        eprintln!(
            "direct (2 children) {wires} wires, {} WireLink bindings",
            w.srel.hotwire.as_ref().unwrap().bindings.len()
        );
        let digest = w.srel.vk_digest();
        drop(w);
        assert_eq!(
            digest,
            relation(2, profile, SlotProduct::Ntt16)?.vk_digest()
        );
        Ok(())
    }

    #[test]
    fn tampered_children_are_invalid_rows() -> Result<()> {
        let _lock = lock();
        let profile = TerminalProfile::CompactZk;
        let (vk, children) = leaves(1, profile)?;
        let p = SpliffProof::from_bytes(&children[0].proof).unwrap();
        let k = profile.rice(1);
        let (hint, rice) = codec::split_hint(&p.rice_response[32..], profile.rank()).unwrap();
        let count = DirectCircuit::product(profile)?.columns() * 64;
        let z = codec::rice_unpack(rice, count, k, 12 << k, u128::MAX).unwrap();
        for change in [
            "digest", "label", "root", "tie", "response", "norm", "infinity", "lift", "operator",
            "round", "endpoint",
        ] {
            let mut bad = p.clone();
            match change {
                "digest" => bad.schnorr_digest[31] ^= 128,
                "label" => bad.schnorr_digest[0] ^= 1,
                "round" => bad.sumcheck_rounds[0].0 .0[1] ^= 1,
                "endpoint" => bad.sumcheck_rounds.last_mut().unwrap().1 .0[7] ^= 1,
                "root" => bad.root_commitment[0][0] ^= 1,
                "tie" => bad.linear_tie_rings[0][0] ^= 1,
                "lift" => {
                    bad.schnorr_digest[0] &= !3;
                    bad.rice_response[0] = (bad.rice_response[0] & 240) | 8;
                }
                "operator" => bad.rice_response[..32].fill(0x77),
                _ => {
                    let mut v = z.clone();
                    match change {
                        "response" => v[0] ^= 1,
                        "norm" => v.fill(3 << k),
                        "infinity" => v[0] = (12 << k) + 1,
                        _ => unreachable!(),
                    }
                    bad.rice_response.truncate(32 + hint.len());
                    bad.rice_response.extend(codec::rice_pack(&v, k).unwrap());
                }
            }
            let mut c = Child {
                statement: children[0].statement,
                proof: bad.to_bytes(),
            };
            assert!(!vk.verify(&c.statement, &c.proof), "{change}");
            // An exceptional carry may become noncanonical for a new
            // base. In that case use the canonical nearest-bin encoding
            // so the malformed response reaches the actual matrix.
            if matches!(
                change,
                "label" | "root" | "lift" | "operator" | "response" | "norm" | "infinity"
            ) && hint.len() > 8 * profile.rank() + 2
            {
                let tail = bad.rice_response.split_off(32 + hint.len());
                bad.rice_response.truncate(32);
                bad.rice_response.resize(32 + 8 * profile.rank() + 2, 0);
                bad.rice_response.extend(tail);
                c.proof = bad.to_bytes();
            }
            // Bypass the native preflight. The unmodified recursive
            // relation itself must reject this decoded assignment.
            let w = compile(&[c], profile, SlotProduct::Ntt16)?;
            let res = try_prove_relation_with_profile(
                &CpuEngine::new(),
                &w.srel,
                &w.statement,
                &w.streams(),
                PrivacyMode::default(),
                profile,
            );
            assert!(
                matches!(res, Err(ProveError::InvalidRow)),
                "{change}: {:?}",
                res.err()
            );
        }
        Ok(())
    }

    #[test]
    fn tampered_wirelink_copy_is_rejected() -> Result<()> {
        let _lock = lock();
        let profile = TerminalProfile::CompactZk;
        let (_, children) = leaves(1, profile)?;
        let mut w = compile(&children, profile, SlotProduct::Ntt16)?;
        // Mutate the first WireLink::Copy into a contradictory Pin while leaving
        // every individual TableSpec row 100% locally valid; proving must reject it.
        let (idx, port) = w
            .srel
            .hotwire
            .as_ref()
            .unwrap()
            .bindings
            .iter()
            .enumerate()
            .find_map(|(i, b)| match *b {
                WireLink::Copy(a, _, _) => Some((i, a)),
                _ => None,
            })
            .expect("expected WireLink::Copy bindings");
        let flipped = u64::from(
            !crate::tests::check_row(&w, port.0 as usize, port.1 as u64)[port.2 as usize],
        );
        w.srel.hotwire.as_mut().unwrap().bindings[idx] = WireLink::Pin(port, 1, flipped);
        let res = try_prove_relation_with_profile(
            &CpuEngine::new(),
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::default(),
            profile,
        );
        assert!(
            res.is_err(),
            "tampered WireLink binding unexpectedly proved"
        );
        Ok(())
    }

    #[test]
    #[ignore = "full standalone proof and 25 full-size verification trials"]
    fn standalone() -> Result<()> {
        let _lock = lock();
        let profile = TerminalProfile::CompactZk;
        let (_, children) = leaves(1, profile)?;
        let w = aggregate_proofs(&children, profile, SlotProduct::Ntt16)?;
        let mut proof = try_prove_relation_with_profile(
            &CpuEngine::new(),
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::default(),
            profile,
        )
        .map_err(|e| format!("{e:?}"))?;
        let mut stmt = w.statement.clone();
        drop(children);
        drop(w);
        let outer = VerifierKey::from_srel(relation(1, profile, SlotProduct::Ntt16)?);
        assert!(outer.verify(&stmt, &proof));
        for i in 0..25 {
            let j = (proof.len() - 1) * i / 24;
            proof[j] ^= 1 << (i % 8);
            assert!(!outer.verify(&stmt, &proof), "proof bit flip {i}");
            proof[j] ^= 1 << (i % 8);
        }
        for i in 0..64 {
            stmt[i] ^= 1 << (i % 8);
            assert!(!outer.verify(&stmt, &proof), "statement byte {i}");
            stmt[i] ^= 1 << (i % 8);
        }
        Ok(())
    }
}
