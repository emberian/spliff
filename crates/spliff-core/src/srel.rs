//! Canonical `.srel` multi-table relation format.
//!
//! Each table carries integer constraints, one-hot chunks and a bit-sliced
//! witness schedule. The bundle also encodes Shout ROMs, Twist memories and
//! Hotwire links. The verification key digest covers the entire encoding.

use alloc::{string::String, vec::Vec};
use zeroize::Zeroize;

pub mod ssa;

pub const SREL_MAGIC: &[u8; 8] = b"SREL\x01\x00\x00\x00";

/// Transpose a tile of packed rows into bit planes or vice versa.
/// Input word i, bit j becomes output word j, bit i (both LSB first).
#[inline]
pub fn transpose32(x: &mut [u32; 32]) {
    #[inline(always)]
    fn swap<const D: usize>(x: &mut [u32; 32], mask: u32) {
        for pair in x.chunks_exact_mut(2 * D) {
            let (a, b) = pair.split_at_mut(D);
            for (l, r) in a.iter_mut().zip(b) {
                let bits = ((*l >> D) ^ *r) & mask;
                *l ^= bits << D;
                *r ^= bits;
            }
        }
    }
    swap::<16>(x, 0x0000_ffff);
    swap::<8>(x, 0x00ff_00ff);
    swap::<4>(x, 0x0f0f_0f0f);
    swap::<2>(x, 0x3333_3333);
    swap::<1>(x, 0x5555_5555);
}

/// Controls local prover execution and scratch-buffer cleanup. With identical
/// inputs and random coins, both modes produce bit-identical commitments,
/// transcripts and zero-knowledge receipts on the wire. The default skips
/// zeros. `ZkConstantTime` pads timing and cache accesses in the paths below
/// and scrubs engine scratch. Neither mode certifies end-to-end constant time.
///
/// The mode covers the operations listed under each variant. Exclusions include
/// - Aborts. A witness that violates the relation or a digit bound ends
///   proving with an error, and the terminal sampler retries by its own rule.
/// - The `Bin1` projection, Gram matrix, digit buckets and link provers.
///   Some of these operations read tables at witness addresses or skip zero terms.
/// - Engine and device kernels (CPU, CUDA, Metal, Vulkan, TPU) beyond the
///   mask of active rings, and the B4 column route built on them.
/// - What the compiler and the CPU do with branch-free source: field
///   reductions are written as compare and select, and nothing checks the
///   emitted instructions or their latency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrivacyMode {
    /// - The engines commit every ring of a panel.
    /// - The host stage-1 images commit every witness word as a ring of
    ///   zeros and ones through the dense block commitment of the PCS.
    /// - The host Z fold masks each public weight with the corresponding
    ///   witness bit and accumulates every live column.
    /// - The host PCS (tree commitment, partial evaluations, layer folds)
    ///   transforms and multiplies every ring, zero or not, including rings
    ///   that are zero by the public layout.
    ///
    /// These host paths avoid witness-indexed tables and zero-dependent skips.
    ZkConstantTime,
    /// Running time and cache footprint can depend on the witness.
    /// - Engines may skip zero witness words and rings and retain scratch
    ///   contents until overwritten or released.
    /// - The host stage-1 images use byte tables indexed by witness bytes
    ///   and skip zero witness words.
    /// - The host Z fold indexes tables of public weight sums by witness bytes.
    /// - The host PCS compares each ring with zero and skips it. That covers
    ///   layout padding and equally a ring the witness happens to leave zero.
    ///
    /// Byte lookups also depend on nonzero values. Use this mode only when
    /// the resulting timing and memory access patterns may be disclosed.
    ZkStructuralZeroSkip,
}

impl Default for PrivacyMode {
    fn default() -> Self {
        Self::ZkStructuralZeroSkip
    }
}

/// Straight-line topological forward bit-slice step (executes across 32/64/512 instances per word).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BitSliceOp {
    /// Load witness/hint bit-plane `hint_idx` into wire `dst`.
    Hint { dst: u32, hint_idx: u32 },
    /// `dst = a & b`
    And { dst: u32, a: u32, b: u32 },
    /// `dst = a ^ b`
    Xor { dst: u32, a: u32, b: u32 },
    /// `dst = ~a` (against all-ones active instance mask)
    Not { dst: u32, a: u32 },
    /// `dst = majority3(a, b, c) = (a & b) | ((a ^ b) & c)` (`1`-cycle `lop3`/`VPTERNLOGD`)
    Maj3 { dst: u32, a: u32, b: u32, c: u32 },
    /// Write bits 1 and 2 of the seven-input population count, LSB numbered 0.
    SkipAdd {
        dst_lo: u32,
        dst_hi: u32,
        inputs: [u32; 7],
    },
    /// Count 1..=31 inputs into consecutive physical bits at `dst`, LSB first.
    /// The arity determines the width, so outputs cannot alias one another.
    PopCount { dst: u32, inputs: Vec<u32> },
}

pub fn popcount_width(n: usize) -> Option<usize> {
    match n {
        1..=15 => Some(4),
        16..=31 => Some(5),
        _ => None,
    }
}

/// Balanced 3:2 reduction. In a column of odd length, consume triples
/// from the front, queue their sums at the back, and keep carries in the
/// vacated prefix for the next column. The largest queue uses 31+15 slots.
/// Inputs are captured before the caller writes any output.
#[inline(always)]
pub fn popcount_planes<T: Copy>(
    inputs: &[u32],
    zero: T,
    read: impl Fn(u32) -> T,
    mut adder: impl FnMut(T, T, T) -> (T, T),
) -> [T; 5] {
    let width = popcount_width(inputs.len()).expect("invalid population count");
    let mut queue = [zero; 46];
    for (v, &i) in queue.iter_mut().zip(inputs) {
        *v = read(i);
    }
    let mut out = [zero; 5];
    let mut n = inputs.len();
    for bit in &mut out[..width] {
        if n == 1 {
            *bit = queue[0];
            break;
        }
        // Only even columns need a zero. The prefix holds live carries
        // from the preceding column, so reset the padding on every pass.
        if n % 2 == 0 {
            queue[n] = zero;
            n += 1;
        }
        for i in 0..n / 2 {
            let (sum, carry) = adder(queue[3 * i], queue[3 * i + 1], queue[3 * i + 2]);
            queue[n + i] = sum;
            queue[i] = carry;
        }
        *bit = queue[3 * (n / 2)];
        n /= 2;
    }
    out
}

/// The 31-input tree uses 15+7+3+1 full adders. Scratch planes are local
/// to the evaluator and never increase the matrix or the committed trace.
pub const POPCOUNT_SCRATCH: usize = 2 * (15 + 7 + 3 + 1);
/// Space for every source, scratch plane, output and a full instruction
/// at a window boundary. A tree is never split between GPU windows.
pub const POPCOUNT_WINDOW: usize = 31 + POPCOUNT_SCRATCH + 5 + 9;

/// Zero-gate `Z`-one-hot chunk (`∑_{v=0}^{2^width - 1} wire[base_wire + v] = 1` over `Z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OneHotChunkSpec {
    pub base_wire: u32,
    pub log_width: u8,
}

/// The constraint on the integer linear form returned by [`SparseRow::coefficients`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowKind {
    /// L(w) = 0.
    Linear,
    /// `L(w) = w[a] * w[b]`.
    Product(u32, u32),
    /// L(w) is 0 or 1.
    AffineBit,
    /// L(w) = 0 with power-of-two weights.
    Weighted,
    /// L(w) = A(w) * B(w), with both factors constrained to be bits.
    BilinearProduct,
}

type Terms<'a> = &'a [(u32, i8)];

/// Borrow the three unshifted forms of a tag-4 gate.
#[derive(Clone, Copy)]
pub struct BilinearProduct<'a> {
    pub out: Terms<'a>,
    pub lhs: Terms<'a>,
    pub rhs: Terms<'a>,
}

impl<'a> BilinearProduct<'a> {
    /// These forms are Boolean by the constant and physical wire checks.
    pub fn is_literal(terms: Terms<'_>) -> bool {
        matches!(terms, [] | [(_, 1)] | [(1, 1), (_, -1)])
    }

    /// Canonical order shared by the Gram matrix, sumcheck and transpose.
    /// Physical bits and their complements already have Booleanity checks.
    /// For a literal factor, use the parity-pruned cone (the other
    /// factor's bit check and parity already force the integer product).
    pub fn cone_forms(self) -> impl Iterator<Item = impl Iterator<Item = (u32, i64)> + Clone + 'a> {
        let Self { out, lhs, rhs } = self;
        let (a, b) = (Self::is_literal(lhs), Self::is_literal(rhs));
        let single = |t| [(t, 1), (&[][..], 0), (&[][..], 0)];
        [
            (!a).then(|| single(lhs)),
            (!b).then(|| single(rhs)),
            (!a && !b && !Self::is_literal(out)).then(|| single(out)),
            Some([(lhs, 1), (rhs, 1), (out, -2)]),
        ]
        .into_iter()
        .flatten()
        .map(|parts| {
            parts
                .into_iter()
                .flat_map(|(ts, scale)| ts.iter().map(move |&(w, k)| (w, i64::from(k) * scale)))
        })
    }
}

/// One sparse integer constraint. Use the constructors, [`Self::kind`] and
/// [`Self::coefficients`] to work with logical wires, including shifted terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseRow {
    /// Raw storage retained for ordinary row literals. May contain a tag
    /// and packed shifts. Never use these words as wire indices.
    #[doc(hidden)]
    pub terms: Vec<(u32, i8)>,
    /// The two physical inputs for a product gate, if present.
    pub mul_pair: Option<(u32, u32)>,
}

impl SparseRow {
    // These markers never occur on the wire. The decoder reserves u32::MAX
    // for every tag, even when the coefficient is zero.
    const BIT: (u32, i8) = (u32::MAX, 0);
    const WEIGHTED: (u32, i8) = (u32::MAX, 1);
    const BILINEAR: (u32, i8) = (u32::MAX, 2);
    const WIRE_BITS: u32 = 24;
    const WIRE_MASK: u32 = (1 << Self::WIRE_BITS) - 1;
    pub const MAX_SHIFT: u32 = 45;

    /// Require L(w) = 0.
    pub fn linear(terms: Vec<(u32, i8)>) -> Self {
        assert!(terms.iter().all(|&(i, _)| i != u32::MAX));
        Self {
            terms,
            mul_pair: None,
        }
    }

    /// Require `L(w) = w[a] * w[b]`.
    pub fn product(terms: Vec<(u32, i8)>, a: u32, b: u32) -> Self {
        Self {
            mul_pair: Some((a, b)),
            ..Self::linear(terms)
        }
    }

    /// Require both inputs to be bits and the output to equal their product.
    /// Store the three forms contiguously without enlarging ordinary rows.
    pub fn bilinear_product(out: Vec<(u32, i8)>, lhs: Vec<(u32, i8)>, rhs: Vec<(u32, i8)>) -> Self {
        let mut terms = Vec::with_capacity(3 + out.len() + lhs.len() + rhs.len());
        terms.extend([
            Self::BILINEAR,
            (out.len().try_into().unwrap(), 0),
            (lhs.len().try_into().unwrap(), 0),
        ]);
        terms.extend(out);
        terms.extend(lhs);
        terms.extend(rhs);
        assert!(terms[3..].iter().all(|&(i, _)| i != u32::MAX));
        Self {
            terms,
            mul_pair: None,
        }
    }

    pub fn bilinear(&self) -> Option<BilinearProduct<'_>> {
        let (None, [Self::BILINEAR, (n, 0), (m, 0), terms @ ..]) =
            (self.mul_pair, self.terms.as_slice())
        else {
            return None;
        };
        let (out, rest) = terms.split_at_checked(*n as usize)?;
        let (lhs, rhs) = rest.split_at_checked(*m as usize)?;
        Some(BilinearProduct { out, lhs, rhs })
    }

    /// Require L(w) to be 0 or 1 without allocating a physical product wire.
    pub fn affine_bit(terms: Vec<(u32, i8)>) -> Self {
        let mut row = Self::linear(terms);
        row.terms.insert(0, Self::BIT);
        row
    }

    /// Each (wire, coefficient, shift) contributes coefficient * 2^shift.
    pub fn weighted(terms: impl IntoIterator<Item = (u32, i8, u8)>) -> Self {
        let terms = terms.into_iter();
        let mut encoded = Vec::with_capacity(1 + terms.size_hint().0);
        encoded.push(Self::WEIGHTED);
        for (w, k, shift) in terms {
            assert!(w <= Self::WIRE_MASK && u32::from(shift) <= Self::MAX_SHIFT);
            encoded.push((w | u32::from(shift) << Self::WIRE_BITS, k));
        }
        Self {
            terms: encoded,
            mul_pair: None,
        }
    }

    fn parts(&self) -> (RowKind, &[(u32, i8)]) {
        match (self.mul_pair, self.terms.as_slice()) {
            (Some((a, b)), terms) => (RowKind::Product(a, b), terms),
            (None, [Self::BIT, terms @ ..]) => (RowKind::AffineBit, terms),
            (None, [Self::WEIGHTED, terms @ ..]) => (RowKind::Weighted, terms),
            (None, terms @ [Self::BILINEAR, ..]) => {
                self.bilinear().map_or((RowKind::Linear, terms), |g| {
                    (RowKind::BilinearProduct, g.out)
                })
            }
            (None, terms) => (RowKind::Linear, terms),
        }
    }

    pub fn kind(&self) -> RowKind {
        self.parts().0
    }

    pub fn is_affine_bit(&self) -> bool {
        self.kind() == RowKind::AffineBit
    }

    /// Both ordinary and weighted zero equations commute with a linear fold.
    pub fn is_linear(&self) -> bool {
        matches!(self.kind(), RowKind::Linear | RowKind::Weighted)
    }

    /// Borrow the i8 terms of an ordinary, unweighted zero equation.
    pub fn linear_terms(&self) -> Option<&[(u32, i8)]> {
        match self.parts() {
            (RowKind::Linear, terms) => Some(terms),
            _ => None,
        }
    }

    /// Relocate a constraint into a larger circuit, preserving the row tag
    /// and each weight. Only weighted rows restrict wire IDs to 24 bits.
    pub fn map_wires(&self, map: impl Fn(u32) -> u32) -> Self {
        let (kind, terms) = self.parts();
        if kind == RowKind::Weighted {
            return Self::weighted(
                terms
                    .iter()
                    .map(|&(w, k)| (map(w & Self::WIRE_MASK), k, (w >> Self::WIRE_BITS) as u8)),
            );
        }
        let mut row = self.clone();
        let start = if kind == RowKind::BilinearProduct {
            3
        } else {
            row.terms.len() - terms.len()
        };
        for (w, _) in &mut row.terms[start..] {
            *w = map(*w);
            assert_ne!(*w, u32::MAX);
        }
        row.mul_pair = self.mul_pair.map(|(a, b)| (map(a), map(b)));
        row
    }

    /// Output wire for the common single-term AND gate `w[out] = w[a] * w[b]`.
    pub fn product_output(&self) -> Option<u32> {
        match self.parts() {
            (RowKind::Product(..), &[(out, 1)]) => Some(out),
            _ => None,
        }
    }

    /// Visit logical wire indices and signed, fully shifted coefficients.
    pub fn coefficients(&self) -> impl ExactSizeIterator<Item = (u32, i64)> + Clone + '_ {
        let (kind, terms) = self.parts();
        terms.iter().map(move |&(w, k)| {
            if kind == RowKind::Weighted {
                let wire = w & Self::WIRE_MASK;
                (wire, i64::from(k).wrapping_shl(w >> Self::WIRE_BITS))
            } else {
                (w, i64::from(k))
            }
        })
    }

    pub fn wires_in_range(&self, width: u32) -> bool {
        if let (RowKind::Weighted, terms) = self.parts() {
            return terms.iter().all(|&(w, _)| {
                w >> Self::WIRE_BITS <= Self::MAX_SHIFT && (w & Self::WIRE_MASK) < width
            });
        }
        self.mul_pair.is_none_or(|(a, b)| a < width && b < width)
            && self.coefficients().all(|(i, _)| i < width)
            && self
                .bilinear()
                .is_none_or(|g| g.lhs.iter().chain(g.rhs).all(|&(i, _)| i < width))
    }

    /// Direct openings use binary wires. Folded V8 uses the full row L1
    /// norm because the folded wires are signed.
    pub fn weighted_headroom_ok(&self, k: usize) -> bool {
        if k != 1 {
            return self.folded_headroom_ok(k);
        }
        let (RowKind::Weighted, terms) = self.parts() else {
            return true;
        };
        let mut sides = [0u128; 2];
        for &(word, c) in terms {
            let shift = word >> Self::WIRE_BITS;
            if shift > Self::MAX_SHIFT {
                return false;
            }
            sides[usize::from(c < 0)] += u128::from(c.unsigned_abs()) << shift;
        }
        sides[0].max(sides[1]) < u128::from(crate::field::P60 / 2)
    }

    /// Apply the folded bound even for a one-column fold. Ordinary linear
    /// rows have small coefficients, but obey exactly the same V8 rule.
    pub fn folded_headroom_ok(&self, k: usize) -> bool {
        let (kind, terms) = self.parts();
        if !matches!(kind, RowKind::Linear | RowKind::Weighted) {
            return true;
        }
        let mut l1 = 0u128;
        for &(word, c) in terms {
            let shift = if kind == RowKind::Weighted {
                word >> Self::WIRE_BITS
            } else {
                0
            };
            if shift > Self::MAX_SHIFT {
                return false;
            }
            l1 += u128::from(c.unsigned_abs()) << shift;
        }
        k != 0
            && l1
                .checked_mul(127 * k as u128)
                .is_some_and(|v| v < u128::from(crate::field::P60 / 2))
    }

    fn valid_word(kind: RowKind, w: u32) -> bool {
        w != u32::MAX && (kind != RowKind::Weighted || w >> Self::WIRE_BITS <= Self::MAX_SHIFT)
    }

    // The tag follows the five-byte terms. Read it before allocating so a
    // tagged row has room for its marker without shifting the payload.
    fn decode(r: &mut Reader<'_>) -> Option<Self> {
        let count = usize::from(r.u16()?);
        let payload = r.take(count * 5)?;
        let kind = match r.u8()? {
            0 => RowKind::Linear,
            1 => RowKind::Product(r.u32()?, r.u32()?),
            2 => RowKind::AffineBit,
            3 => RowKind::Weighted,
            4 => RowKind::BilinearProduct,
            _ => return None,
        };
        let (marker, mul_pair) = match kind {
            RowKind::Linear | RowKind::BilinearProduct => (None, None),
            RowKind::Product(a, b) => {
                if a == u32::MAX || b == u32::MAX {
                    return None;
                }
                (None, Some((a, b)))
            }
            RowKind::AffineBit => (Some(Self::BIT), None),
            RowKind::Weighted => (Some(Self::WEIGHTED), None),
        };
        // Read both factor lengths before allocating a tag-4 row. Write
        // the header first so no payload needs to move.
        let (mut terms, lhs, rhs) = if kind == RowKind::BilinearProduct {
            let n = usize::from(r.u16()?);
            let lhs = r.take(n * 5)?;
            let m = usize::from(r.u16()?);
            let rhs = r.take(m * 5)?;
            let mut terms = Vec::with_capacity(3 + count + n + m);
            terms.extend([Self::BILINEAR, (count as u32, 0), (n as u32, 0)]);
            (terms, lhs, rhs)
        } else {
            let mut terms = Vec::with_capacity(count + usize::from(marker.is_some()));
            terms.extend(marker);
            (terms, &[][..], &[][..])
        };
        for bytes in [payload, lhs, rhs] {
            for &[a, b, c, d, k] in bytes.as_chunks::<5>().0 {
                let w = u32::from_le_bytes([a, b, c, d]);
                if !Self::valid_word(kind, w) {
                    return None;
                }
                terms.push((w, k as i8));
            }
        }
        Some(Self { terms, mul_pair })
    }

    fn encode_terms(out: &mut Vec<u8>, kind: RowKind, terms: Terms<'_>) -> Option<()> {
        out.extend_from_slice(&u16::try_from(terms.len()).ok()?.to_le_bytes());
        for &(w, k) in terms {
            if !Self::valid_word(kind, w) {
                return None;
            }
            out.extend_from_slice(&w.to_le_bytes());
            out.push(k as u8);
        }
        Some(())
    }

    fn encode(&self, out: &mut Vec<u8>) -> Option<()> {
        let (kind, terms) = self.parts();
        Self::encode_terms(out, kind, terms)?;
        match kind {
            RowKind::Linear => out.push(0),
            RowKind::Product(u, v) => {
                if u == u32::MAX || v == u32::MAX {
                    return None;
                }
                out.push(1);
                out.extend_from_slice(&u.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            RowKind::AffineBit => out.push(2),
            RowKind::Weighted => out.push(3),
            RowKind::BilinearProduct => {
                let g = self.bilinear()?;
                out.push(4);
                Self::encode_terms(out, kind, g.lhs)?;
                Self::encode_terms(out, kind, g.rhs)?;
            }
        }
        Some(())
    }
}

/// Specification of a single execution/circuit table inside an `.srel` bundle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableSpec {
    pub name: String,
    /// Total committed `{0,1}` wires per single logical row (`wire 0 = const 0`, `wire 1 = const 1`).
    pub num_wires: u32,
    /// Leading public input wires tied to statement (`0` for private internal tables).
    pub public_ties: u32,
    /// Number of external hint bit-planes consumed by `forward_schedule`.
    pub num_hints: u32,
    /// Zero-gate `Z`-one-hot pointer chunks embedded in this row.
    pub onehot_chunks: Vec<OneHotChunkSpec>,
    /// Linear, weighted, product and virtual bit constraints over the integers.
    pub constraints: Vec<SparseRow>,
    /// Verified forward bit-slice evaluator schedule.
    pub forward_schedule: Vec<BitSliceOp>,
}

/// `Shout` static read-only lookup table (`bytecode`, `65536` byte-pair LUT, `SiLU`, `opcode_lut`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShoutRomSpec {
    pub name: String,
    pub log_entries: u8,
    pub value_cols: Vec<Vec<i64>>,
    pub reader_table: u16,
    pub addr_chunks: Vec<OneHotChunkSpec>,
    /// Virtual output linear hooks (`0` committed copy wires needed!).
    pub virtual_out_id: u16,
}

impl ShoutRomSpec {
    /// The link protocol reads value columns through an address of two or
    /// more chunks, and such a ROM has at least one column. A shorter
    /// address only declares a pointer: its lookups are linear rows of the
    /// relation, and it declares no values that nothing would check.
    pub fn values_are_read(&self) -> bool {
        self.value_cols.is_empty() == (self.addr_chunks.len() < 2)
    }
}

/// `Twist` read-write register or RAM space with write increments `Δ` and vectorized block offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwistMemSpec {
    pub name: String,
    pub log_cells: u8,
    /// Block window width `1` for scalar word/register access, `4..32` for vectorized precompile ports.
    pub block_words: u16,
    pub accessor_table: u16,
    pub addr_chunks: Vec<OneHotChunkSpec>,
    /// Bit-wires encoding signed/unsigned write increment `Δ(u) = v_new - v_old`.
    pub delta_wires: Vec<(u32, i64)>,
}

/// Virtual operand read across tables via a `Hotwire` pointer (`0` re-committed operand bits).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VirtualOperandSpec {
    pub source_table: u16,
    pub target_space: u16,
    pub word_offset: u16,
}

/// Start of a little-endian bit string (table, physical row, first wire).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Port(pub u16, pub u32, pub u32);

/// Fixed wiring in the verification key. Each read consumer is one
/// unsigned limb. The producer must have the same bound in the link field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireLink {
    Copy(Port, Port, u16),
    Pin(Port, u8, u64),
    /// Same wire intervals on successive physical rows. The last two
    /// fields are the source and destination row strides, respectively.
    CopyStride(Port, Port, u16, u16, u32, u32),
    /// Constant bit string on count rows, starting at the given port.
    PinStride(Port, u8, u64, u16, u32),
    /// (Shout index, value column, first reader wire, bits) on every row.
    Rom(u16, u16, u32, u8),
    /// (Twist index, first accessor wire, bits) before every increment.
    Memory(u16, u32, u8),
    /// Unsigned operand on every source row. The destination is the
    /// column origin Port(source_table, 0, first_wire).
    Virtual { read_index: u32, dst: Port, bits: u16 },
    /// Exact unsigned product on every row. The output spans a_bits + b_bits
    /// wires. Both the product and its encoding must fit below P60.
    Product {
        table: u16,
        a: u32,
        b: u32,
        out: u32,
        a_bits: u8,
        b_bits: u8,
    },
    /// Bitwise XOR of two wire intervals on every row of the table.
    /// The link sumcheck enforces 2*a*b = a + b - out separately per bit.
    Xor {
        table: u16,
        a: u32,
        b: u32,
        out: u32,
        bits: u16,
    },
    /// Zero-sumcheck Off-Diagonal Gram column-equality invariant (`0` extra proof bytes):
    /// enforces `sum_{a < L - 1} (G[a,a] + G[a+1,a+1] - 2*G[a+1,a]) == 0` over `Z`
    /// on single-panel folded layouts (`nt == L <= k`), certifying all active rows
    /// `0..L` of every table are bit-for-bit identical.
    UniformColumns,
}

impl WireLink {
    /// Count of logical bindings represented by this descriptor.
    pub fn repetitions(self) -> u16 {
        match self {
            Self::CopyStride(_, _, _, count, ..) | Self::PinStride(_, _, _, count, _) => count,
            _ => 1,
        }
    }

    /// Resolve one repetition with checked physical row arithmetic.
    pub fn instance(self, i: u16) -> Option<Self> {
        let advance = |Port(t, r, w): Port, step: u32| {
            Some(Port(t, r.checked_add(step.checked_mul(u32::from(i))?)?, w))
        };
        match self {
            Self::CopyStride(a, b, n, count, da, db) if count >= 2 && i < count && da > 0 && db > 0 =>
                Some(Self::Copy(advance(a, da)?, advance(b, db)?, n)),
            Self::PinStride(a, n, x, count, da) if count >= 2 && i < count && da > 0 =>
                Some(Self::Pin(advance(a, da)?, n, x)),
            Self::CopyStride(..) | Self::PinStride(..) => None,
            _ => (i == 0).then_some(self),
        }
    }

    /// Visit the port bounds for validation and wire gathers. Repeated
    /// rows have identical wire intervals and monotonically increasing addresses.
    pub fn visit(self, s: &SrelBundle, mut f: impl FnMut(Port, u32)) -> Option<()> {
        match self {
            Self::CopyStride(..) | Self::PinStride(..) => {
                // Same tables and wire intervals throughout. All row
                // addresses increase, so the two endpoints bound the run.
                for i in [0, self.repetitions().checked_sub(1)?] {
                    match self.instance(i)? {
                        Self::Copy(a, b, n) if n > 0 => {
                            f(a, n.into());
                            f(b, n.into());
                        }
                        Self::Pin(a, n @ 1..=64, v) if n == 64 || v >> n == 0 => f(a, n.into()),
                        _ => return None,
                    }
                }
            }
            Self::Copy(a, b, n) if n > 0 => {
                f(a, n.into());
                f(b, n.into());
            }
            Self::Pin(a, n @ 1..=64, v) if n == 64 || v >> n == 0 => f(a, n.into()),
            Self::Rom(i, j, w, n @ 1..=32) => {
                let rom = s.shout_roms.get(i as usize)?;
                let column = rom.value_cols.get(j as usize)?;
                if rom.addr_chunks.len() < 2
                    || column.iter().any(|&v| !(0..1i64 << n).contains(&v))
                {
                    return None;
                }
                f(Port(rom.reader_table, 0, w), n.into());
            }
            Self::Virtual { read_index, dst, bits: n @ 1..=32 } => {
                let v = s.hotwire.as_ref()?.virtual_reads.get(read_index as usize)?;
                if dst.0 != v.source_table || dst.1 != 0 {
                    return None;
                }
                f(dst, n.into());
            }
            Self::Memory(i, w, n @ 1..=32) => {
                let mem = s.twist_memories.get(i as usize)?;
                f(Port(mem.accessor_table, 0, w), n.into());
            }
            Self::Product {
                table,
                a,
                b,
                out,
                a_bits,
                b_bits,
            } => {
                let width = u32::from(a_bits) + u32::from(b_bits);
                if a_bits == 0 || b_bits == 0 || width > 59 {
                    return None;
                }
                f(Port(table, 0, a), a_bits.into());
                f(Port(table, 0, b), b_bits.into());
                f(Port(table, 0, out), width);
            }
            Self::Xor { table, a, b, out, bits } if bits != 0 => {
                for start in [a, b, out] {
                    f(Port(table, 0, start), bits.into());
                }
            }
            Self::UniformColumns => {}
            _ => return None,
        }
        Some(())
    }

    fn encode(self, out: &mut Vec<u8>) {
        fn port(out: &mut Vec<u8>, Port(t, r, w): Port) {
            out.extend(t.to_le_bytes());
            out.extend(r.to_le_bytes());
            out.extend(w.to_le_bytes());
        }
        match self {
            Self::Copy(a, b, n) => {
                out.push(0);
                port(out, a);
                port(out, b);
                out.extend(n.to_le_bytes());
            }
            Self::Pin(a, n, v) => {
                out.push(1);
                port(out, a);
                out.push(n);
                out.extend(v.to_le_bytes());
            }
            Self::CopyStride(a, b, n, count, da, db) => {
                out.push(7);
                port(out, a);
                port(out, b);
                out.extend(n.to_le_bytes());
                out.extend(count.to_le_bytes());
                out.extend(da.to_le_bytes());
                out.extend(db.to_le_bytes());
            }
            Self::PinStride(a, n, x, count, da) => {
                out.push(8);
                port(out, a);
                out.push(n);
                out.extend(x.to_le_bytes());
                out.extend(count.to_le_bytes());
                out.extend(da.to_le_bytes());
            }
            Self::Rom(i, j, w, n) => {
                out.push(2);
                out.extend(i.to_le_bytes());
                out.extend(j.to_le_bytes());
                out.extend(w.to_le_bytes());
                out.push(n);
            }
            Self::Memory(i, w, n) => {
                out.push(3);
                out.extend(i.to_le_bytes());
                out.extend(w.to_le_bytes());
                out.push(n);
            }
            Self::Product {
                table,
                a,
                b,
                out: dst,
                a_bits,
                b_bits,
            } => {
                out.push(4);
                out.extend(table.to_le_bytes());
                out.extend(a.to_le_bytes());
                out.extend(b.to_le_bytes());
                out.extend(dst.to_le_bytes());
                out.extend([a_bits, b_bits]);
            }
            Self::Xor { table, a, b, out: dst, bits } => {
                out.push(9);
                out.extend(table.to_le_bytes());
                out.extend(a.to_le_bytes());
                out.extend(b.to_le_bytes());
                out.extend(dst.to_le_bytes());
                out.extend(bits.to_le_bytes());
            }
            Self::UniformColumns => out.push(5),
            Self::Virtual { read_index, dst, bits } => {
                out.push(6);
                out.extend(read_index.to_le_bytes());
                port(out, dst);
                out.extend(bits.to_le_bytes());
            }
        }
    }
    fn decode(r: &mut Reader<'_>) -> Option<Self> {
        let port = |r: &mut Reader<'_>| Some(Port(r.u16()?, r.u32()?, r.u32()?));
        Some(match r.u8()? {
            0 => Self::Copy(port(r)?, port(r)?, r.u16()?),
            1 => Self::Pin(port(r)?, r.u8()?, r.i64()? as u64),
            2 => Self::Rom(r.u16()?, r.u16()?, r.u32()?, r.u8()?),
            3 => Self::Memory(r.u16()?, r.u32()?, r.u8()?),
            4 => Self::Product {
                table: r.u16()?,
                a: r.u32()?,
                b: r.u32()?,
                out: r.u32()?,
                a_bits: r.u8()?,
                b_bits: r.u8()?,
            },
            5 => Self::UniformColumns,
            6 => Self::Virtual {
                read_index: r.u32()?,
                dst: port(r)?,
                bits: r.u16()?,
            },
            7 => Self::CopyStride(port(r)?, port(r)?, r.u16()?, r.u16()?, r.u32()?, r.u32()?),
            8 => Self::PinStride(port(r)?, r.u8()?, r.i64()? as u64, r.u16()?, r.u32()?),
            9 => Self::Xor {
                table: r.u16()?,
                a: r.u32()?,
                b: r.u32()?,
                out: r.u32()?,
                bits: r.u16()?,
            },
            _ => return None,
        })
    }
}

/// `Hotwire` cycle-pointer linking across unordered instruction/precompile tables (`σ_cyc ∈ [0, T)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotwireLinkSpec {
    /// Participating `(table_idx, cycle_pointer_chunks, start_state_wires, end_state_wires)`.
    pub regions: Vec<(u16, Vec<OneHotChunkSpec>, Vec<u32>, Vec<u32>)>,
    pub virtual_reads: Vec<VirtualOperandSpec>,
    /// Nonempty lists use Hotwire tag 2. Tag 1 retains its original bytes.
    pub bindings: Vec<WireLink>,
}

impl HotwireLinkSpec {
    /// Pack consecutive, equally oriented bit runs without reordering bindings.
    /// Run this when building the relation, before hashing it. Decoding an
    /// existing key must preserve its original descriptor boundaries.
    pub fn coalesce_bindings(&mut self) {
        use WireLink::{Copy, Pin};
        fn follows(a: Port, n: u32, b: Port) -> bool {
            a.0 == b.0 && a.1 == b.1 && a.2.checked_add(n) == Some(b.2)
        }
        fn valid_pin(n: u8, v: u64) -> bool {
            n == 64 || ((1..64).contains(&n) && v >> n == 0)
        }

        let mut len = 0;
        for i in 0..self.bindings.len() {
            let mut next = self.bindings[i];
            match (self.bindings[..len].last_mut(), next) {
                (Some(Copy(a, b, n)), Copy(c, d, m))
                    if *n > 0 && *n < u16::MAX && m > 0
                        && follows(*a, (*n).into(), c) && follows(*b, (*n).into(), d)
                        && c.2.checked_add(m.into()).is_some()
                        && d.2.checked_add(m.into()).is_some() =>
                {
                    let take = m.min(u16::MAX - *n);
                    *n += take;
                    if take == m {
                        continue;
                    }
                    let advance = |Port(t, r, w)| Port(t, r, w + u32::from(take));
                    next = Copy(advance(c), advance(d), m - take);
                }
                (Some(Pin(a, n, v)), Pin(b, m, x))
                    if *n < 64 && valid_pin(*n, *v) && valid_pin(m, x)
                        && follows(*a, (*n).into(), b)
                        && b.2.checked_add(m.into()).is_some() =>
                {
                    let take = m.min(64 - *n);
                    *v |= x << *n;
                    *n += take;
                    if take == m {
                        continue;
                    }
                    next = Pin(Port(b.0, b.1, b.2 + u32::from(take)), m - take, x >> take);
                }
                _ => {}
            }
            self.bindings[len] = next;
            len += 1;
        }
        self.bindings.truncate(len);
    }
}

/// Canonical `.srel` relation bundle (single-table hashes to 19-table zkEVMs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SrelBundle {
    pub name: String,
    pub tables: Vec<TableSpec>,
    pub shout_roms: Vec<ShoutRomSpec>,
    pub twist_memories: Vec<TwistMemSpec>,
    pub hotwire: Option<HotwireLinkSpec>,
}

impl SrelBundle {
    /// Fixed Copy and Pin endpoints declare a table's extent in the key.
    /// Row-wise links (including Product and Virtual) have no fixed extent.
    pub fn check_row_counts(&self, rows: &[usize]) -> Option<()> {
        if rows.len() != self.tables.len() {
            return None;
        }
        let Some(hw) = &self.hotwire else { return Some(()) };
        let mut extent = alloc::vec![0; rows.len()];
        let mut include = |Port(t, r, _): Port| {
            let end = extent.get_mut(usize::from(t))?;
            *end = (*end).max(usize::try_from(r).ok()?.checked_add(1)?);
            Some(())
        };
        for &link in &hw.bindings {
            // Strides are positive. instance also rejects arithmetic overflow.
            match link.instance(link.repetitions().checked_sub(1)?)? {
                WireLink::Copy(a, b, _) => {
                    include(a)?;
                    include(b)?;
                }
                WireLink::Pin(a, ..) => include(a)?,
                _ => {}
            }
        }
        // Tables with public ties cannot append unlinked rows beyond their
        // fixed Copy/Pin extent; private tables need only cover linked rows.
        self.tables
            .iter()
            .zip(extent.iter().zip(rows))
            .all(|(t, (&end, &n))| {
                end == 0 || if t.public_ties > 0 { n == end } else { n >= end }
            })
            .then_some(())
    }

    /// Enable the zero-sumcheck Off-Diagonal Gram cross-column equality check on this bundle.
    pub fn with_uniform_columns(mut self) -> Self {
        let hw = self.hotwire.get_or_insert_with(|| HotwireLinkSpec {
            regions: Vec::new(),
            virtual_reads: Vec::new(),
            bindings: Vec::new(),
        });
        if !hw
            .bindings
            .iter()
            .any(|l| matches!(l, WireLink::UniformColumns))
        {
            hw.bindings.push(WireLink::UniformColumns);
        }
        self
    }

    /// True iff this bundle requests the Off-Diagonal Gram cross-column equality check.
    pub fn has_uniform_columns(&self) -> bool {
        self.hotwire.as_ref().is_some_and(|hw| {
            hw.bindings
                .iter()
                .any(|l| matches!(l, WireLink::UniformColumns))
        })
    }

    /// True iff `hotwire` carries regions, virtual reads, or non-Gram `WireLink` bindings
    /// that require the interactive link sumcheck protocol.
    pub fn has_link_protocol(&self) -> bool {
        self.hotwire.as_ref().is_some_and(|hw| {
            !hw.regions.is_empty()
                || !hw.virtual_reads.is_empty()
                || hw
                    .bindings
                    .iter()
                    .any(|l| !matches!(l, WireLink::UniformColumns))
        })
    }

    /// Deterministic 32-byte verification-key identity `vk_id = blake3(canonical_bytes)`.
    pub fn vk_digest(&self) -> [u8; 32] {
        let bytes = self.encode();
        *blake3::hash(&bytes).as_bytes()
    }

    /// Canonical little-endian `.srel` binary encoding (`SREL\x01\0\0\0`...).
    /// Panics for invalid raw row terms or lengths exceeding the wire integer width.
    pub fn encode(&self) -> Vec<u8> {
        self.try_encode()
            .expect("invalid SrelBundle term or length")
    }

    /// Checked canonical encoder rejecting invalid raw row terms and length overflow.
    pub fn try_encode(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(SREL_MAGIC);
        push_str(&mut out, &self.name)?;
        out.extend_from_slice(&u32::try_from(self.tables.len()).ok()?.to_le_bytes());
        for t in &self.tables {
            push_str(&mut out, &t.name)?;
            out.extend_from_slice(&t.num_wires.to_le_bytes());
            out.extend_from_slice(&t.public_ties.to_le_bytes());
            out.extend_from_slice(&t.num_hints.to_le_bytes());
            out.extend_from_slice(&u32::try_from(t.onehot_chunks.len()).ok()?.to_le_bytes());
            for c in &t.onehot_chunks {
                out.extend_from_slice(&c.base_wire.to_le_bytes());
                out.push(c.log_width);
            }
            out.extend_from_slice(&u32::try_from(t.constraints.len()).ok()?.to_le_bytes());
            for r in &t.constraints {
                r.encode(&mut out)?;
            }
            out.extend_from_slice(&u32::try_from(t.forward_schedule.len()).ok()?.to_le_bytes());
            for op in &t.forward_schedule {
                match *op {
                    BitSliceOp::Hint { dst, hint_idx } => {
                        out.push(0);
                        out.extend_from_slice(&dst.to_le_bytes());
                        out.extend_from_slice(&hint_idx.to_le_bytes());
                    }
                    BitSliceOp::And { dst, a, b } => {
                        out.push(1);
                        out.extend_from_slice(&dst.to_le_bytes());
                        out.extend_from_slice(&a.to_le_bytes());
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                    BitSliceOp::Xor { dst, a, b } => {
                        out.push(2);
                        out.extend_from_slice(&dst.to_le_bytes());
                        out.extend_from_slice(&a.to_le_bytes());
                        out.extend_from_slice(&b.to_le_bytes());
                    }
                    BitSliceOp::Not { dst, a } => {
                        out.push(3);
                        out.extend_from_slice(&dst.to_le_bytes());
                        out.extend_from_slice(&a.to_le_bytes());
                    }
                    BitSliceOp::Maj3 { dst, a, b, c } => {
                        out.push(4);
                        out.extend_from_slice(&dst.to_le_bytes());
                        out.extend_from_slice(&a.to_le_bytes());
                        out.extend_from_slice(&b.to_le_bytes());
                        out.extend_from_slice(&c.to_le_bytes());
                    }
                    BitSliceOp::PopCount { dst, ref inputs } => {
                        popcount_width(inputs.len())?;
                        out.extend([6, inputs.len() as u8]);
                        out.extend_from_slice(&dst.to_le_bytes());
                        for x in inputs {
                            out.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    BitSliceOp::SkipAdd {
                        dst_lo,
                        dst_hi,
                        inputs,
                    } => {
                        out.push(5);
                        out.extend_from_slice(&dst_lo.to_le_bytes());
                        out.extend_from_slice(&dst_hi.to_le_bytes());
                        for x in inputs {
                            out.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                }
            }
        }
        out.extend_from_slice(&u32::try_from(self.shout_roms.len()).ok()?.to_le_bytes());
        for rom in &self.shout_roms {
            if !rom.values_are_read() {
                return None;
            }
            push_str(&mut out, &rom.name)?;
            out.push(rom.log_entries);
            out.extend_from_slice(&u32::try_from(rom.value_cols.len()).ok()?.to_le_bytes());
            for col in &rom.value_cols {
                out.extend_from_slice(&u32::try_from(col.len()).ok()?.to_le_bytes());
                for &v in col {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out.extend_from_slice(&rom.reader_table.to_le_bytes());
            push_chunks(&mut out, &rom.addr_chunks)?;
            out.extend_from_slice(&rom.virtual_out_id.to_le_bytes());
        }
        out.extend_from_slice(&u32::try_from(self.twist_memories.len()).ok()?.to_le_bytes());
        for mem in &self.twist_memories {
            push_str(&mut out, &mem.name)?;
            out.push(mem.log_cells);
            out.extend_from_slice(&mem.block_words.to_le_bytes());
            out.extend_from_slice(&mem.accessor_table.to_le_bytes());
            push_chunks(&mut out, &mem.addr_chunks)?;
            out.extend_from_slice(&u32::try_from(mem.delta_wires.len()).ok()?.to_le_bytes());
            for &(w, weight) in &mem.delta_wires {
                out.extend_from_slice(&w.to_le_bytes());
                out.extend_from_slice(&weight.to_le_bytes());
            }
        }
        match &self.hotwire {
            None => out.push(0),
            Some(hw) => {
                out.push(if hw.bindings.is_empty() { 1 } else { 2 });
                out.extend_from_slice(&u32::try_from(hw.regions.len()).ok()?.to_le_bytes());
                for (table_idx, chunks, start_wires, end_wires) in &hw.regions {
                    out.extend_from_slice(&table_idx.to_le_bytes());
                    push_chunks(&mut out, chunks)?;
                    push_u32_vec(&mut out, start_wires)?;
                    push_u32_vec(&mut out, end_wires)?;
                }
                out.extend_from_slice(&u32::try_from(hw.virtual_reads.len()).ok()?.to_le_bytes());
                for vr in &hw.virtual_reads {
                    out.extend_from_slice(&vr.source_table.to_le_bytes());
                    out.extend_from_slice(&vr.target_space.to_le_bytes());
                    out.extend_from_slice(&vr.word_offset.to_le_bytes());
                }
                if !hw.bindings.is_empty() {
                    out.extend(u32::try_from(hw.bindings.len()).ok()?.to_le_bytes());
                    for link in &hw.bindings {
                        link.encode(&mut out);
                    }
                }
            }
        }
        Some(out)
    }

    /// Canonical `.srel` binary decoder (`decode(&b.encode()) == Some(b)`), rejecting invalid
    /// tags, truncated frames, non-UTF-8 names, and any trailing bytes.
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        let magic = r.take(8)?;
        if magic != SREL_MAGIC {
            return None;
        }
        let name = r.str()?;
        let n_tables = r.u32()? as usize;
        // At least seven u32 fields per table, including the name length.
        if n_tables > r.rem() / 28 {
            return None;
        }
        let mut tables = Vec::with_capacity(n_tables.min(64));
        for _ in 0..n_tables {
            let t_name = r.str()?;
            let num_wires = r.u32()?;
            let public_ties = r.u32()?;
            let num_hints = r.u32()?;
            let onehot_chunks = r.chunks()?;
            let constraints = r.rows()?;
            let n_ops = r.u32()? as usize;
            // The shortest instructions contain a tag and two u32 operands.
            if n_ops > r.rem() / 9 {
                return None;
            }
            let mut forward_schedule = Vec::with_capacity(n_ops.min(4096));
            for _ in 0..n_ops {
                let op = match r.u8()? {
                    0 => BitSliceOp::Hint {
                        dst: r.u32()?,
                        hint_idx: r.u32()?,
                    },
                    1 => BitSliceOp::And {
                        dst: r.u32()?,
                        a: r.u32()?,
                        b: r.u32()?,
                    },
                    2 => BitSliceOp::Xor {
                        dst: r.u32()?,
                        a: r.u32()?,
                        b: r.u32()?,
                    },
                    3 => BitSliceOp::Not {
                        dst: r.u32()?,
                        a: r.u32()?,
                    },
                    4 => BitSliceOp::Maj3 {
                        dst: r.u32()?,
                        a: r.u32()?,
                        b: r.u32()?,
                        c: r.u32()?,
                    },
                    5 => {
                        let dst_lo = r.u32()?;
                        let dst_hi = r.u32()?;
                        let inputs = [
                            r.u32()?,
                            r.u32()?,
                            r.u32()?,
                            r.u32()?,
                            r.u32()?,
                            r.u32()?,
                            r.u32()?,
                        ];
                        BitSliceOp::SkipAdd {
                            dst_lo,
                            dst_hi,
                            inputs,
                        }
                    }
                    6 => {
                        let n = r.u8()? as usize;
                        popcount_width(n)?;
                        let dst = r.u32()?;
                        let inputs = (0..n).map(|_| r.u32()).collect::<Option<_>>()?;
                        BitSliceOp::PopCount { dst, inputs }
                    }
                    _ => return None,
                };
                forward_schedule.push(op);
            }
            tables.push(TableSpec {
                name: t_name,
                num_wires,
                public_ties,
                num_hints,
                onehot_chunks,
                constraints,
                forward_schedule,
            });
        }
        let n_roms = r.u32()? as usize;
        if n_roms > r.rem() {
            return None;
        }
        let mut shout_roms = Vec::with_capacity(n_roms.min(64));
        for _ in 0..n_roms {
            let rom_name = r.str()?;
            let log_entries = r.u8()?;
            let n_cols = r.u32()? as usize;
            if n_cols > r.rem() {
                return None;
            }
            let mut value_cols = Vec::with_capacity(n_cols.min(64));
            for _ in 0..n_cols {
                let col_len = r.u32()? as usize;
                if col_len > r.rem() / 8 {
                    return None;
                }
                let mut col = Vec::with_capacity(col_len);
                for _ in 0..col_len {
                    col.push(r.i64()?);
                }
                value_cols.push(col);
            }
            let reader_table = r.u16()?;
            let addr_chunks = r.chunks()?;
            let virtual_out_id = r.u16()?;
            let rom = ShoutRomSpec {
                name: rom_name,
                log_entries,
                value_cols,
                reader_table,
                addr_chunks,
                virtual_out_id,
            };
            if !rom.values_are_read() {
                return None;
            }
            shout_roms.push(rom);
        }
        let n_mems = r.u32()? as usize;
        if n_mems > r.rem() {
            return None;
        }
        let mut twist_memories = Vec::with_capacity(n_mems.min(64));
        for _ in 0..n_mems {
            let mem_name = r.str()?;
            let log_cells = r.u8()?;
            let block_words = r.u16()?;
            let accessor_table = r.u16()?;
            let addr_chunks = r.chunks()?;
            let n_deltas = r.u32()? as usize;
            if n_deltas > r.rem() / 12 {
                return None;
            }
            let mut delta_wires = Vec::with_capacity(n_deltas);
            for _ in 0..n_deltas {
                delta_wires.push((r.u32()?, r.i64()?));
            }
            twist_memories.push(TwistMemSpec {
                name: mem_name,
                log_cells,
                block_words,
                accessor_table,
                addr_chunks,
                delta_wires,
            });
        }
        let hotwire = match r.u8()? {
            0 => None,
            tag @ (1 | 2) => {
                let n_regions = r.u32()? as usize;
                if n_regions > r.rem() {
                    return None;
                }
                let mut regions = Vec::with_capacity(n_regions.min(64));
                for _ in 0..n_regions {
                    let table_idx = r.u16()?;
                    let chunks = r.chunks()?;
                    let start_wires = r.u32_vec()?;
                    let end_wires = r.u32_vec()?;
                    regions.push((table_idx, chunks, start_wires, end_wires));
                }
                let n_vreads = r.u32()? as usize;
                if n_vreads > r.rem() / 6 {
                    return None;
                }
                let mut virtual_reads = Vec::with_capacity(n_vreads);
                for _ in 0..n_vreads {
                    virtual_reads.push(VirtualOperandSpec {
                        source_table: r.u16()?,
                        target_space: r.u16()?,
                        word_offset: r.u16()?,
                    });
                }
                let mut bindings = Vec::new();
                if tag == 2 {
                    let n = r.u32()? as usize;
                    if n == 0 || n > r.rem() {
                        return None;
                    }
                    for _ in 0..n {
                        bindings.push(WireLink::decode(&mut r)?);
                    }
                }
                Some(HotwireLinkSpec {
                    regions,
                    virtual_reads,
                    bindings,
                })
            }
            _ => return None,
        };
        if r.rem() != 0 {
            return None;
        }
        Some(Self {
            name,
            tables,
            shout_roms,
            twist_memories,
            hotwire,
        })
    }

    /// Parse one table and hash the canonical bytes without allocating its schedule.
    /// The only permitted link metadata is a single `UniformColumns` marker.
    pub fn decode_single_table_for_verify(bytes: &[u8]) -> Option<(Self, [u8; 32])> {
        let mut r = Reader(bytes);
        if r.take(8)? != SREL_MAGIC {
            return None;
        }
        let name = r.str()?;
        if r.u32()? != 1 {
            return None;
        }
        let t_name = r.str()?;
        let num_wires = r.u32()?;
        let public_ties = r.u32()?;
        let num_hints = r.u32()?;
        let onehot_chunks = r.chunks()?;
        let constraints = r.rows()?;
        // Validate forward_schedule framing canonically without allocating Vec<BitSliceOp>.
        let n_ops = r.u32()? as usize;
        if n_ops > r.rem() / 9 {
            return None;
        }
        for _ in 0..n_ops {
            let skip = match r.u8()? {
                0 | 3 => 8,
                1 | 2 => 12,
                4 => 16,
                5 => 36,
                6 => {
                    let n = r.u8()? as usize;
                    popcount_width(n)?;
                    4 * (1 + n)
                }
                _ => return None,
            };
            r.take(skip)?;
        }
        // Single-table unlinked verifier requires zero ROMs, zero Twist memories, and either
        // no Hotwire (tag 0) or a pure Off-Diagonal Gram UniformColumns marker (tag 2, 0 regions,
        // 0 virtual_reads, 1 binding = WireLink::UniformColumns).
        if r.u32()? != 0 || r.u32()? != 0 {
            return None;
        }
        let hotwire = match r.u8()? {
            0 => None,
            2 => {
                if r.u32()? != 0 || r.u32()? != 0 || r.u32()? != 1 || r.u8()? != 5 {
                    return None;
                }
                Some(HotwireLinkSpec {
                    regions: Vec::new(),
                    virtual_reads: Vec::new(),
                    bindings: alloc::vec![WireLink::UniformColumns],
                })
            }
            _ => return None,
        };
        if r.rem() != 0 {
            return None;
        }
        let digest = *blake3::hash(bytes).as_bytes();
        let bundle = Self {
            name,
            tables: alloc::vec![TableSpec {
                name: t_name,
                num_wires,
                public_ties,
                num_hints,
                onehot_chunks,
                constraints,
                forward_schedule: Vec::new(),
            }],
            shout_roms: Vec::new(),
            twist_memories: Vec::new(),
            hotwire,
        };
        Some((bundle, digest))
    }
}

/// Reuse one checked schedule and wire buffer for a stream of rows.
pub struct RowEvaluator<'a> {
    table: &'a TableSpec,
    wires: Vec<bool>,
}

impl RowEvaluator<'_> {
    /// The returned row remains available until the next evaluation.
    pub fn evaluate(&mut self, public: &[bool], hints: &[bool]) -> Option<&[bool]> {
        self.table.evaluate_row(public, hints, &mut self.wires)?;
        Some(&self.wires)
    }

    /// Evaluate one row of a packed batch. Public words are row-major,
    /// hint planes are hint-major, and both use least significant bit first.
    pub fn evaluate_packed(
        &mut self,
        public: &[u32],
        hints: &[u32],
        rows: usize,
        row: usize,
    ) -> Option<&[bool]> {
        let ties = self.table.public_ties as usize;
        let stride = ties.div_ceil(32);
        let pitch = rows.div_ceil(32);
        if row >= rows
            || public.len() != rows.checked_mul(stride)?
            || hints.len() != pitch.checked_mul(self.table.num_hints as usize)?
        {
            return None;
        }
        let words = &public[row * stride..][..stride];
        for (dst, &word) in self.wires[2..2 + ties].chunks_mut(32).zip(words) {
            for (i, bit) in dst.iter_mut().enumerate() {
                *bit = word >> i & 1 != 0;
            }
        }
        // Read each requested hint directly from its plane.
        self.table.execute(&mut self.wires, |i| {
            hints[i * pitch + row / 32] >> (row % 32) & 1 != 0
        })?;
        Some(&self.wires)
    }
}

impl Drop for RowEvaluator<'_> {
    fn drop(&mut self) {
        self.wires.as_mut_slice().zeroize();
    }
}

impl TableSpec {
    /// Translate into the existing ten-word GPU/TPU instruction set.
    /// Doubling a triple makes SkipAdd return the sum and carry. Scratch
    /// ids start at num_wires and are reused only after all outputs copy.
    pub fn lower_popcounts(&self) -> Option<alloc::borrow::Cow<'_, [BitSliceOp]>> {
        use alloc::borrow::Cow;
        use BitSliceOp::*;
        if !self.forward_schedule.iter().any(|op| matches!(op, PopCount { .. })) {
            return Some(Cow::Borrowed(&self.forward_schedule));
        }
        self.num_wires.checked_add(POPCOUNT_SCRATCH as u32)?;
        if !self.check_schedule() {
            return None;
        }
        let mut ops = Vec::with_capacity(self.forward_schedule.len());
        for op in &self.forward_schedule {
            if let PopCount { dst, inputs } = op {
                let mut next = self.num_wires;
                let bits = popcount_planes(inputs, 0, |i| i, |a, b, c| {
                    let lo = next;
                    next += 2;
                    ops.push(SkipAdd {
                        dst_lo: lo,
                        dst_hi: lo + 1,
                        inputs: [a, a, b, b, c, c, 0],
                    });
                    (lo, lo + 1)
                });
                for (j, &a) in bits[..popcount_width(inputs.len())?].iter().enumerate() {
                    ops.push(Xor { dst: *dst + j as u32, a, b: 0 });
                }
            } else {
                ops.push(op.clone());
            }
        }
        Some(Cow::Owned(ops))
    }

    /// Check initialization before every read, protected inputs, index bounds
    /// and distinct SkipAdd destinations. Scratch wires may be reused.
    pub fn check_schedule(&self) -> bool {
        self.validate_schedule(&mut Vec::new())
    }

    /// Validate once before executing multiple rows of this table.
    pub fn row_evaluator(&self) -> Option<RowEvaluator<'_>> {
        let mut wires = Vec::new();
        self.validate_schedule(&mut wires)
            .then_some(RowEvaluator { table: self, wires })
    }

    fn validate_schedule(&self, written: &mut Vec<bool>) -> bool {
        let nw = self.num_wires as usize;
        let pt = self.public_ties as usize;
        let nh = self.num_hints as usize;
        if nw < 2 || pt > nw - 2 {
            return false;
        }
        let min_dst = 2 + pt;
        written.clear();
        if written.try_reserve_exact(nw).is_err() {
            return false;
        }
        written.resize(nw, false);
        written[..min_dst].fill(true);
        for op in &self.forward_schedule {
            match *op {
                BitSliceOp::Hint { dst, hint_idx } => {
                    let (d, hi) = (dst as usize, hint_idx as usize);
                    if d < min_dst || d >= nw || hi >= nh {
                        return false;
                    }
                    written[d] = true;
                }
                BitSliceOp::And { dst, a, b } | BitSliceOp::Xor { dst, a, b } => {
                    let (d, ia, ib) = (dst as usize, a as usize, b as usize);
                    if d < min_dst
                        || d >= nw
                        || ia >= nw
                        || ib >= nw
                        || !written[ia]
                        || !written[ib]
                    {
                        return false;
                    }
                    written[d] = true;
                }
                BitSliceOp::Not { dst, a } => {
                    let (d, ia) = (dst as usize, a as usize);
                    if d < min_dst || d >= nw || ia >= nw || !written[ia] {
                        return false;
                    }
                    written[d] = true;
                }
                BitSliceOp::Maj3 { dst, a, b, c } => {
                    let (d, ia, ib, ic) = (dst as usize, a as usize, b as usize, c as usize);
                    if d < min_dst
                        || d >= nw
                        || ia >= nw
                        || ib >= nw
                        || ic >= nw
                        || !written[ia]
                        || !written[ib]
                        || !written[ic]
                    {
                        return false;
                    }
                    written[d] = true;
                }
                BitSliceOp::PopCount { dst, ref inputs } => {
                    let Some(width) = popcount_width(inputs.len()) else { return false };
                    let d = dst as usize;
                    if d < min_dst || d > nw.saturating_sub(width)
                        || inputs.iter().any(|&i| written.get(i as usize) != Some(&true))
                    {
                        return false;
                    }
                    written[d..d + width].fill(true);
                }
                BitSliceOp::SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs,
                } => {
                    let (dl, dh) = (dst_lo as usize, dst_hi as usize);
                    if dl < min_dst || dl >= nw || dh < min_dst || dh >= nw || dl == dh {
                        return false;
                    }
                    if inputs
                        .iter()
                        .any(|&ix| ix as usize >= nw || !written[ix as usize])
                    {
                        return false;
                    }
                    written[dl] = true;
                    written[dh] = true;
                }
            }
        }
        true
    }

    /// Evaluate the schedule and check all one-hot chunks and integer constraints.
    pub fn check_forward_satisfies_matrix(&self, pub_inputs: &[bool], hints: &[bool]) -> bool {
        self.evaluated_row(pub_inputs, hints).is_some()
    }

    /// Evaluate the same row that passed the integer matrix checks.
    pub fn checked_row(&self, pub_inputs: &[bool], hints: &[bool]) -> Option<Vec<bool>> {
        let mut row = self.evaluated_row(pub_inputs, hints)?;
        Some(core::mem::take(&mut row.wires))
    }

    // Keep the scratch under RowEvaluator's drop guard, including on failure.
    fn evaluated_row(&self, pub_inputs: &[bool], hints: &[bool]) -> Option<RowEvaluator<'_>> {
        if pub_inputs.len() != self.public_ties as usize || hints.len() != self.num_hints as usize {
            return None;
        }
        let mut row = self.row_evaluator()?;
        row.evaluate(pub_inputs, hints)?;
        Some(row)
    }

    fn evaluate_row(&self, pub_inputs: &[bool], hints: &[bool], w: &mut [bool]) -> Option<()> {
        let pt = self.public_ties as usize;
        if pub_inputs.len() != pt || hints.len() != self.num_hints as usize {
            return None;
        }
        w[2..2 + pt].copy_from_slice(pub_inputs);
        self.execute(w, |i| hints[i])
    }

    fn execute(&self, w: &mut [bool], hint: impl Fn(usize) -> bool) -> Option<()> {
        // The validation bitmap doubles as row storage. Untouched wires
        // are false and each other wire is initialized before its first read.
        w[0] = false;
        w[1] = true;
        for op in &self.forward_schedule {
            match *op {
                BitSliceOp::Hint { dst, hint_idx } => {
                    w[dst as usize] = hint(hint_idx as usize);
                }
                BitSliceOp::And { dst, a, b } => {
                    w[dst as usize] = w[a as usize] & w[b as usize];
                }
                BitSliceOp::Xor { dst, a, b } => {
                    w[dst as usize] = w[a as usize] ^ w[b as usize];
                }
                BitSliceOp::Not { dst, a } => {
                    w[dst as usize] = !w[a as usize];
                }
                BitSliceOp::Maj3 { dst, a, b, c } => {
                    let (x, y, z) = (w[a as usize], w[b as usize], w[c as usize]);
                    w[dst as usize] = (x & y) | ((x ^ y) & z);
                }
                BitSliceOp::PopCount { dst, ref inputs } => {
                    let width = popcount_width(inputs.len())?;
                    let d = dst as usize;
                    let count: u32 = inputs.iter().map(|&i| u32::from(w[i as usize])).sum();
                    for j in 0..width {
                        w[d + j] = count & (1 << j) != 0;
                    }
                }
                BitSliceOp::SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs,
                } => {
                    let sum: u32 = inputs.iter().map(|&i| u32::from(w[i as usize])).sum();
                    w[dst_lo as usize] = sum & 2 != 0;
                    w[dst_hi as usize] = sum & 4 != 0;
                }
            }
        }
        if !self.check_assignment(w) {
            w.zeroize();
            return None;
        }
        Some(())
    }

    /// Check the integer relation independently of the witness generator.
    pub fn check_assignment(&self, w: &[bool]) -> bool {
        self.check_matrix(w).is_some()
    }

    fn check_matrix(&self, w: &[bool]) -> Option<()> {
        let nw = self.num_wires as usize;
        if nw < 2 || w.len() != nw || w[0] || !w[1] {
            return None;
        }
        for chunk in &self.onehot_chunks {
            if chunk.log_width >= 30 {
                return None;
            }
            let base = chunk.base_wire as usize;
            let width = 1usize << chunk.log_width;
            let bits = w.get(base..base.checked_add(width)?)?;
            if bits.iter().map(|&bit| u32::from(bit)).sum::<u32>() != 1 {
                return None;
            }
        }
        let eval = |terms: Terms<'_>| {
            terms.iter().try_fold(0i64, |acc, &(i, k)| {
                acc.checked_add(i64::from(k) * i64::from(*w.get(i as usize)?))
            })
        };
        for row in &self.constraints {
            let (kind, terms) = row.parts();
            let valid = match kind {
                RowKind::Weighted => {
                    // A term has magnitude at most 2^52. Even a full
                    // u16-length row fits in i128 before cancellation.
                    let mut lhs = 0i128;
                    for &(word, k) in terms {
                        let shift = word >> SparseRow::WIRE_BITS;
                        if shift > SparseRow::MAX_SHIFT {
                            return None;
                        }
                        let bit = *w.get((word & SparseRow::WIRE_MASK) as usize)?;
                        lhs += (i128::from(k) * i128::from(bit)) << shift;
                    }
                    lhs == 0
                }
                RowKind::Linear => eval(terms)? == 0,
                RowKind::AffineBit => (0..=1).contains(&eval(terms)?),
                RowKind::BilinearProduct => {
                    let g = row.bilinear()?;
                    let bit = |terms: Terms<'_>| {
                        let n = eval(terms)?;
                        (0..=1).contains(&n).then_some(n)
                    };
                    eval(g.out)? == bit(g.lhs)? * bit(g.rhs)?
                }
                RowKind::Product(u, v) => {
                    eval(terms)? == i64::from(*w.get(u as usize)? & *w.get(v as usize)?)
                }
            };
            if !valid {
                return None;
            }
        }
        Some(())
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) -> Option<()> {
    let b = s.as_bytes();
    out.extend_from_slice(&u32::try_from(b.len()).ok()?.to_le_bytes());
    out.extend_from_slice(b);
    Some(())
}

fn push_chunks(out: &mut Vec<u8>, chunks: &[OneHotChunkSpec]) -> Option<()> {
    out.extend_from_slice(&u32::try_from(chunks.len()).ok()?.to_le_bytes());
    for c in chunks {
        out.extend_from_slice(&c.base_wire.to_le_bytes());
        out.push(c.log_width);
    }
    Some(())
}

fn push_u32_vec(out: &mut Vec<u8>, xs: &[u32]) -> Option<()> {
    out.extend_from_slice(&u32::try_from(xs.len()).ok()?.to_le_bytes());
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    Some(())
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    #[inline(always)]
    fn rem(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }

    #[inline(always)]
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    #[inline(always)]
    fn u16(&mut self) -> Option<u16> {
        let b = self.take(2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline(always)]
    fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline(always)]
    fn i64(&mut self) -> Option<i64> {
        let b = self.take(8)?;
        Some(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn str(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        let bytes = self.take(len)?;
        Some(String::from(core::str::from_utf8(bytes).ok()?))
    }

    fn rows(&mut self) -> Option<Vec<SparseRow>> {
        let n = self.u32()? as usize;
        if n > self.rem() / 3 {
            return None;
        }
        let mut rows = Vec::with_capacity(n.min(4096));
        for _ in 0..n {
            rows.push(SparseRow::decode(self)?);
        }
        Some(rows)
    }

    fn chunks(&mut self) -> Option<Vec<OneHotChunkSpec>> {
        let n = self.u32()? as usize;
        if n > self.rem() / 5 {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(OneHotChunkSpec {
                base_wire: self.u32()?,
                log_width: self.u8()?,
            });
        }
        Some(out)
    }

    fn u32_vec(&mut self) -> Option<Vec<u32>> {
        let n = self.u32()? as usize;
        if n > self.rem() / 4 {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.u32()?);
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn popcount_uses_only_live_columns() {
        let inputs: [u32; 31] = core::array::from_fn(|i| i as u32);
        for n in 1..=31 {
            // Lane i has exactly i set inputs for every i from 0 through n.
            let mut adders = 0;
            let planes = popcount_planes(
                &inputs[..n],
                0u32,
                |i| !((2u32 << i) - 1),
                |a, b, c| {
                    adders += 1;
                    (a ^ b ^ c, (a & b) | ((a ^ b) & c))
                },
            );
            assert_eq!(adders, n - n.count_ones() as usize);
            for i in 0..=n {
                for (j, &plane) in planes.iter().enumerate() {
                    assert_eq!((plane >> i) & 1, ((i >> j) & 1) as u32);
                }
            }
        }
    }

    #[test]
    fn checked_rows_reuse_scratch_and_reject_uninitialized_inputs() {
        use BitSliceOp::*;
        let mut table = TableSpec {
            name: String::new(),
            num_wires: 6,
            public_ties: 1,
            num_hints: 1,
            constraints: alloc::vec![SparseRow::linear(alloc::vec![(4, 1), (2, -1)])],
            onehot_chunks: Vec::new(),
            forward_schedule: alloc::vec![
                Hint { dst: 3, hint_idx: 0 },
                Xor { dst: 3, a: 3, b: 1 },
                And { dst: 4, a: 3, b: 2 },
            ],
        };
        {
            let mut rows = table.row_evaluator().unwrap();
            for (p, h) in [(true, false), (true, true), (false, true), (true, false)] {
                let row = rows.evaluate(&[p], &[h]);
                assert_eq!(row, table.checked_row(&[p], &[h]).as_deref());
                if p && h {
                    assert!(row.is_none());
                } else {
                    assert_eq!(row.unwrap(), [false, true, p, !h, p, false]);
                }
            }
        }
        table.forward_schedule.swap(0, 1);
        assert!(!table.check_schedule());
        assert!(table.row_evaluator().is_none());
        assert!(table.checked_row(&[false], &[false]).is_none());
    }

    #[test]
    fn packed_rows_match_scalar_across_word_boundaries() {
        let table = TableSpec {
            name: String::new(),
            num_wires: 37,
            public_ties: 33,
            num_hints: 2,
            constraints: Vec::new(),
            onehot_chunks: Vec::new(),
            forward_schedule: alloc::vec![
                BitSliceOp::Hint { dst: 35, hint_idx: 1 },
                BitSliceOp::Hint { dst: 36, hint_idx: 0 },
            ],
        };
        let public: [u32; 66] = core::array::from_fn(|i| (i as u32).wrapping_mul(0x9e37_79b9));
        let hints = [0xdead_beefu32, 0, 0x9876_5432, 1];
        let mut eval = table.row_evaluator().unwrap();
        for r in 0..33 {
            let p: [bool; 33] =
                core::array::from_fn(|i| public[2 * r + i / 32] >> (i % 32) & 1 != 0);
            let h: [bool; 2] =
                core::array::from_fn(|i| hints[2 * i + r / 32] >> (r % 32) & 1 != 0);
            assert_eq!(
                eval.evaluate_packed(&public, &hints, 33, r),
                table.checked_row(&p, &h).as_deref()
            );
        }
        assert!(eval.evaluate_packed(&public, &hints, 33, 33).is_none());
        assert!(eval.evaluate_packed(&public[..65], &hints, 33, 0).is_none());
        assert!(eval.evaluate_packed(&public, &hints[..3], 33, 0).is_none());
    }

    #[test]
    fn weighted_equations_allow_wide_cancellation_and_reject_invalid_shifts() {
        let terms = core::iter::repeat_n((1, 127, 45), 4096)
            .chain(core::iter::repeat_n((1, -127, 45), 4096));
        let mut table = TableSpec {
            name: String::new(),
            num_wires: 2,
            public_ties: 0,
            num_hints: 0,
            constraints: alloc::vec![SparseRow::weighted(terms)],
            onehot_chunks: Vec::new(),
            forward_schedule: Vec::new(),
        };
        assert!(table.check_assignment(&[false, true]));
        table.constraints[0].terms[1].0 |= 64 << SparseRow::WIRE_BITS;
        assert!(!table.constraints[0].wires_in_range(2));
        assert!(!table.check_assignment(&[false, true]));
        let mut row = SparseRow::weighted([(1, 1, 0)]);
        row.terms[1].0 |= 64 << SparseRow::WIRE_BITS;
        assert!(!row.weighted_headroom_ok(1));
        assert!(!row.folded_headroom_ok(1));
    }

    #[test]
    fn coalesce_bindings_preserves_runs_and_barriers() {
        use WireLink::{Copy, Pin};
        let a = |w| Port(0, 7, w);
        let b = |w| Port(1, 3, w);
        let mut hw = HotwireLinkSpec {
            regions: Vec::new(),
            virtual_reads: Vec::new(),
            bindings: alloc::vec![
                Copy(a(0), b(2), 8),
                Copy(a(8), b(10), 65528),
                Copy(a(65536), b(65538), 7),
                Copy(a(65543), b(0), 8),
                Pin(a(0), 1, 1),
                Pin(a(1), 63, 1),
                Pin(a(64), 8, 0xab),
                Pin(a(72), 64, 0x1234_5678_9abc_def0),
                Pin(a(136), 8, 0x34),
                Pin(Port(0, 8, 144), 1, 0),
                Pin(Port(1, 8, 145), 1, 1),
                Pin(Port(1, 8, 146), 1, 2), // malformed high bit
                Copy(a(1), b(1), 0),
                Copy(a(1), b(1), 1),
                WireLink::Memory(0, 0, 1),
                Copy(a(2), b(2), 1),
            ],
        };
        let mut expected = alloc::vec![
            Copy(a(0), b(2), u16::MAX),
            Copy(a(65535), b(65537), 8),
            Copy(a(65543), b(0), 8),
            Pin(a(0), 64, 3),
            Pin(a(64), 64, 0x3456_789a_bcde_f0ab),
            Pin(a(128), 16, 0x3412),
        ];
        expected.extend_from_slice(&hw.bindings[9..]);
        for _ in 0..2 {
            hw.coalesce_bindings();
            assert_eq!(hw.bindings, expected);
        }
    }

    #[test]
    fn row_tags_preserve_wire_bytes_in_both_decoders() {
        let rows = alloc::vec![
            SparseRow::linear(alloc::vec![(0x21000001, -1)]),
            SparseRow::product(alloc::vec![(4, 1)], 2, 3),
            SparseRow::affine_bit(alloc::vec![(2, -2)]),
            SparseRow::weighted([(0xffffff, -3, 45)]),
            SparseRow::bilinear_product(
                alloc::vec![(4, 1)],
                alloc::vec![(2, -1)],
                alloc::vec![(5, 1)]
            ),
        ];
        assert!(rows[0].coefficients().eq([(0x21000001, -1)]));
        assert_eq!(rows[1].product_output(), Some(4));
        assert!(rows[2].coefficients().eq([(2, -2)]));
        assert!(!rows[2].is_linear());
        assert!(rows[2].linear_terms().is_none());
        assert!(rows[3].is_linear());
        assert!(rows[3].linear_terms().is_none());
        assert!(rows[3].coefficients().eq([(0xffffff, -3i64 << 45)]));
        assert!(rows[3].wires_in_range(1 << 24));
        assert!(!rows[3].wires_in_range(0xffffff));
        assert!(rows[3].weighted_headroom_ok(1));
        assert!(!rows[3].weighted_headroom_ok(1024));
        let unit45 = SparseRow::weighted([(2, 1, 45), (3, -1, 45)]);
        assert!(unit45.weighted_headroom_ok(1));
        assert!(unit45.weighted_headroom_ok(64));
        assert!(!unit45.weighted_headroom_ok(128));
        assert!(!unit45.weighted_headroom_ok(1024));
        let mapped: Vec<_> = rows.iter().map(|r| r.map_wires(|w| w - 1)).collect();
        assert_eq!(mapped[0].linear_terms(), Some(&[(0x21000000, -1)][..]));
        assert_eq!(
            rows[0].map_wires(|w| w >> 24),
            SparseRow::linear(alloc::vec![(33, -1)])
        );
        assert_eq!(mapped[1], SparseRow::product(alloc::vec![(3, 1)], 1, 2));
        assert_eq!(mapped[2], SparseRow::affine_bit(alloc::vec![(1, -2)]));
        assert_eq!(mapped[3], SparseRow::weighted([(0xfffffe, -3, 45)]));
        assert_eq!(
            mapped[4],
            SparseRow::bilinear_product(
                alloc::vec![(3, 1)],
                alloc::vec![(1, -1)],
                alloc::vec![(4, 1)]
            )
        );
        assert!(rows[4].coefficients().eq([(4, 1)]));
        assert!(!rows[4].wires_in_range(5));
        assert!(rows[4].wires_in_range(6));
        let bundle = SrelBundle {
            name: String::new(),
            tables: alloc::vec![TableSpec {
                name: String::new(),
                num_wires: 0x21000002,
                public_ties: 0,
                num_hints: 0,
                onehot_chunks: Vec::new(),
                constraints: rows,
                forward_schedule: Vec::new(),
            }],
            shout_roms: Vec::new(),
            twist_memories: Vec::new(),
            hotwire: None,
        };
        let mut bytes = bundle.encode();
        // Two empty names, one table, no chunks. Each row carries one term.
        let rows: &[u8] = &[
            1, 0, 1, 0, 0, 33, 255, 0, // linear, full 32-bit wire
            1, 0, 4, 0, 0, 0, 1, 1, 2, 0, 0, 0, 3, 0, 0, 0, // product
            1, 0, 2, 0, 0, 0, 254, 2, // affine bit
            1, 0, 255, 255, 255, 45, 253, 3, // weighted, maximum shift
            1, 0, 4, 0, 0, 0, 1, 4, // product output and tag
            1, 0, 2, 0, 0, 0, 255, // left
            1, 0, 5, 0, 0, 0, 1, // right
        ];
        let start = 40;
        assert_eq!(&bytes[start..start + rows.len()], rows);
        assert_eq!(SrelBundle::decode(&bytes).as_ref(), Some(&bundle));
        let (decoded, digest) = SrelBundle::decode_single_table_for_verify(&bytes).unwrap();
        assert_eq!(decoded, bundle);
        assert_eq!(digest, bundle.vk_digest());
        // Reserved wire, excessive shift and unknown tag.
        for (offset, replacement) in [
            (2, &u32::MAX.to_le_bytes()[..]),
            (16, &u32::MAX.to_le_bytes()[..]),
            (20, &u32::MAX.to_le_bytes()[..]),
            (37, &[46]),
            (39, &[5]),
            (48, &[255, 255]),
            (50, &u32::MAX.to_le_bytes()[..]),
            (55, &[255, 255]),
            (57, &u32::MAX.to_le_bytes()[..]),
        ] {
            let range = start + offset..start + offset + replacement.len();
            bytes[range.clone()].copy_from_slice(replacement);
            assert!(SrelBundle::decode(&bytes).is_none());
            assert!(SrelBundle::decode_single_table_for_verify(&bytes).is_none());
            bytes[range].copy_from_slice(&rows[offset..offset + replacement.len()]);
        }
    }

    #[test]
    fn bilinear_checks_each_signed_input_even_when_the_other_is_zero() {
        let mut table = TableSpec {
            name: String::new(),
            num_wires: 5,
            num_hints: 0,
            public_ties: 3,
            constraints: Vec::new(),
            onehot_chunks: Vec::new(),
            forward_schedule: Vec::new(),
        };
        for u in -2..=3 {
            for v in -2..=3 {
                for z in -2..=3 {
                    let row = SparseRow::bilinear_product(
                        alloc::vec![(4, z)],
                        alloc::vec![(2, u)],
                        alloc::vec![(3, v)],
                    );
                    let expected = matches!(u, 0 | 1) && matches!(v, 0 | 1) && z == u * v;
                    assert_eq!(
                        row.bilinear()
                            .unwrap()
                            .cone_forms()
                            .all(|form| { matches!(form.map(|(_, k)| k).sum::<i64>(), 0 | 1) }),
                        expected
                    );
                    table.constraints = alloc::vec![row];
                    assert_eq!(
                        table.check_forward_satisfies_matrix(&[true; 3], &[]),
                        expected
                    );
                }
            }
        }
        table.constraints = alloc::vec![SparseRow::bilinear_product(
            Vec::new(),
            Vec::new(),
            alloc::vec![(5, 0)]
        )];
        assert!(!table.check_assignment(&[false, true, false, false, false]));
    }

    #[test]
    fn rom_values_need_a_chunked_address() {
        let pointer = ShoutRomSpec {
            name: String::from("sbox"),
            log_entries: 0,
            value_cols: Vec::new(),
            reader_table: 0,
            addr_chunks: Vec::new(),
            virtual_out_id: 0,
        };
        let bundle = |rom: &ShoutRomSpec| SrelBundle {
            name: String::from("rom"),
            tables: alloc::vec![TableSpec {
                name: String::from("t"),
                num_wires: 8,
                public_ties: 0,
                num_hints: 0,
                onehot_chunks: Vec::new(),
                constraints: Vec::new(),
                forward_schedule: Vec::new(),
            }],
            shout_roms: alloc::vec![rom.clone()],
            twist_memories: Vec::new(),
            hotwire: None,
        };
        let chunk = OneHotChunkSpec {
            base_wire: 2,
            log_width: 0,
        };
        let bytes = bundle(&pointer).try_encode().unwrap();
        assert_eq!(SrelBundle::decode(&bytes).unwrap(), bundle(&pointer));
        // Zero and one chunk: a value column has no reader.
        for chunks in [Vec::new(), alloc::vec![chunk]] {
            let mut rom = pointer.clone();
            rom.addr_chunks = chunks;
            assert!(bundle(&rom).try_encode().is_some());
            rom.value_cols.push(alloc::vec![42]);
            assert!(!rom.values_are_read());
            assert!(bundle(&rom).try_encode().is_none());
        }
        // The same declaration written by hand does not decode.
        let at = bytes.windows(4).position(|w| w == b"sbox").unwrap() + 5;
        assert_eq!(bytes[at..at + 4], [0; 4]);
        let mut forged = bytes.clone();
        forged[at] = 1;
        let column = [1u32.to_le_bytes().as_slice(), 42i64.to_le_bytes().as_slice()].concat();
        forged.splice(at + 4..at + 4, column);
        assert!(SrelBundle::decode(&forged).is_none());
        // Two chunks read their columns and need one.
        let mut rom = pointer.clone();
        rom.addr_chunks = alloc::vec![chunk, chunk];
        assert!(bundle(&rom).try_encode().is_none());
        rom.value_cols.push(alloc::vec![42]);
        let read = bundle(&rom).try_encode().unwrap();
        assert_eq!(SrelBundle::decode(&read).unwrap(), bundle(&rom));
    }

    #[test]
    fn srel_encode_decode_roundtrip_full() {
        let bundle = SrelBundle {
            name: String::from("test_full_srel"),
            tables: alloc::vec![TableSpec {
                name: String::from("alu"),
                num_wires: 12,
                public_ties: 2,
                num_hints: 2,
                onehot_chunks: alloc::vec![OneHotChunkSpec {
                    base_wire: 4,
                    log_width: 1,
                }],
                constraints: alloc::vec![
                    SparseRow::product(alloc::vec![(6, 1)], 2, 3),
                    SparseRow::linear(alloc::vec![(2, 1), (3, 1), (6, -2), (7, -1)]),
                ],
                forward_schedule: alloc::vec![
                    BitSliceOp::Hint {
                        dst: 4,
                        hint_idx: 0,
                    },
                    BitSliceOp::Hint {
                        dst: 5,
                        hint_idx: 1,
                    },
                    BitSliceOp::And { dst: 6, a: 2, b: 3 },
                    BitSliceOp::Xor { dst: 7, a: 2, b: 3 },
                    BitSliceOp::Not { dst: 8, a: 6 },
                    BitSliceOp::Maj3 {
                        dst: 9,
                        a: 2,
                        b: 3,
                        c: 4,
                    },
                    BitSliceOp::SkipAdd {
                        dst_lo: 10,
                        dst_hi: 11,
                        inputs: [1, 2, 3, 4, 5, 0, 0],
                    },
                ],
            }],
            shout_roms: alloc::vec![ShoutRomSpec {
                name: String::from("lut"),
                log_entries: 1,
                value_cols: alloc::vec![alloc::vec![10, -20]],
                reader_table: 0,
                addr_chunks: alloc::vec![
                    OneHotChunkSpec {
                        base_wire: 4,
                        log_width: 1,
                    },
                    OneHotChunkSpec {
                        base_wire: 6,
                        log_width: 0,
                    },
                ],
                virtual_out_id: 1,
            }],
            twist_memories: alloc::vec![TwistMemSpec {
                name: String::from("regs"),
                log_cells: 5,
                block_words: 1,
                accessor_table: 0,
                addr_chunks: alloc::vec![OneHotChunkSpec {
                    base_wire: 4,
                    log_width: 1,
                }],
                delta_wires: alloc::vec![(7, 1), (8, -2)],
            }],
            hotwire: Some(HotwireLinkSpec {
                regions: alloc::vec![(
                    0,
                    alloc::vec![OneHotChunkSpec {
                        base_wire: 4,
                        log_width: 1,
                    }],
                    alloc::vec![2],
                    alloc::vec![7],
                )],
                bindings: Default::default(),
                virtual_reads: alloc::vec![VirtualOperandSpec {
                    source_table: 0,
                    target_space: 0,
                    word_offset: 0,
                }],
            }),
        };
        let encoded = bundle.encode();
        assert_eq!(SrelBundle::decode(&encoded), Some(bundle.clone()));
        let mut wired = bundle.clone();
        let a = Port(0, 0, 2);
        wired.hotwire.as_mut().unwrap().bindings = alloc::vec![
            WireLink::Copy(a, Port(0, 1, 4), 2),
            WireLink::Pin(a, 64, u64::MAX),
            WireLink::CopyStride(a, Port(0, 1, 4), 2, 3, 2, 4),
            WireLink::PinStride(a, 64, u64::MAX, 5, 7),
            WireLink::Rom(0, 0, 5, 8),
            WireLink::Memory(0, 3, 32),
            WireLink::Virtual { read_index: 0, dst: Port(0, 0, 3), bits: 8 },
            WireLink::Product {
                table: 0,
                a: 2,
                b: 4,
                out: 7,
                a_bits: 2,
                b_bits: 3
            },
            WireLink::UniformColumns,
        ];
        let mut with_edges = wired.encode();
        assert_eq!(SrelBundle::decode(&with_edges), Some(wired));
        let first = encoded.len() + 4;
        for len in encoded.len()..with_edges.len() {
            assert!(SrelBundle::decode(&with_edges[..len]).is_none());
        }
        with_edges[first] = 9;
        assert!(SrelBundle::decode(&with_edges).is_none());
        // Single-table Off-Diagonal Gram UniformColumns marker roundtrips through Wasm verifier decoder.
        let uniform_single = SrelBundle {
            name: String::from("uniform_single"),
            tables: alloc::vec![bundle.tables[0].clone()],
            shout_roms: Vec::new(),
            twist_memories: Vec::new(),
            hotwire: None,
        }
        .with_uniform_columns();
        assert!(uniform_single.has_uniform_columns());
        assert!(!uniform_single.has_link_protocol());
        let uniform_bytes = uniform_single.encode();
        assert_eq!(SrelBundle::decode(&uniform_bytes), Some(uniform_single.clone()));
        let (decoded_single, digest) =
            SrelBundle::decode_single_table_for_verify(&uniform_bytes).expect("single decode");
        assert_eq!(digest, uniform_single.vk_digest());
        assert!(decoded_single.has_uniform_columns());
        assert!(!decoded_single.has_link_protocol());
        // There is only one canonical encoding of an empty binding list.
        with_edges.truncate(first);
        with_edges[encoded.len()..].fill(0);
        assert!(SrelBundle::decode(&with_edges).is_none());
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert_eq!(SrelBundle::decode(&trailing), None);
        assert!(bundle.tables[0].check_schedule());
        assert!(bundle.tables[0].check_forward_satisfies_matrix(&[true, true], &[true, false]));
        assert!(!bundle.tables[0].check_forward_satisfies_matrix(&[true, true], &[true, true]));
        // Constants and public inputs are read-only.
        let mut bad = bundle.tables[0].clone();
        bad.forward_schedule[0] = BitSliceOp::Hint {
            dst: 2,
            hint_idx: 0,
        };
        assert!(!bad.check_schedule());
        assert!(bad.checked_row(&[true, true], &[true, false]).is_none());
    }
}
