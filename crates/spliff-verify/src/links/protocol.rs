//! Shared Fiat-Shamir schedule. The verifier supplies a byte reader
//! for Channel. No oracle values are trusted by the final equation.
use super::{
    bin1::{Bin1, R},
    fold::{bits, width, Layout, Row, TAU},
};
use alloc::{vec, vec::Vec};
use spliff_core::srel::{Port, WireLink};
use spliff_core::{
    field::{pow60, signed60, sub60, P60},
    OneHotChunkSpec as Chunk, SrelBundle, Transcript, E4 as F,
};

use crate::folded::lt_prefix_e4;
pub use crate::{pcs::draw_e4_vec as point, tensor_bin1::eq_e4 as eq_table};

mod rom;

pub fn at(r: &[F], i: usize) -> F {
    if r.len() < usize::BITS as usize && i >= 1 << r.len() {
        return F::ZERO;
    }
    crate::pcs::eq_bits_e4(r, i)
}
pub use crate::range::eq_points as eq;
/// Sum eq(x,j) eq(y,j+1), dropping the overflow at the high bit.
pub fn shifted(x: &[F], y: &[F]) -> F {
    let (mut complete, mut carry) = (F::ZERO, F::ONE);
    for (&a, &b) in x.iter().zip(y) {
        let lo = F::ONE.sub(a);
        let hi = F::ONE.sub(b);
        complete = complete
            .mul(a.mul(b).add(lo.mul(hi)))
            .add(carry.mul(lo).mul(b));
        carry = carry.mul(a).mul(hi);
    }
    complete
}
/// Multilinear extension of u < t in both arguments.
pub fn less(u: &[F], t: &[F]) -> F {
    let mut v = F::ZERO;
    for (&a, &b) in u.iter().zip(t) {
        let lo = F::ONE.sub(a);
        v = v.mul(a.mul(b).add(lo.mul(F::ONE.sub(b)))).add(lo.mul(b));
    }
    v
}
pub type Linear = Vec<(usize, F)>;
#[cfg(target_family = "wasm")]
mod selectors;
#[cfg(target_family = "wasm")]
pub use selectors::Selectors;
#[cfg(not(target_family = "wasm"))]
pub type Selectors = Linear;

pub type Limbs = Vec<(usize, usize, F)>;
#[derive(Clone)]
pub enum Factor {
    W(Linear),
    /// Little-endian runs of bits, each weighted as an unsigned integer.
    Limbs(Limbs),
    Eq(Vec<F>),
    /// Weighted public row selectors for a cohort of fixed links.
    Select(Selectors),
    /// One coefficient per live row, implicitly zero at padded rows.
    Projected(alloc::sync::Arc<Vec<F>>),
    /// Selected rows separated by constant strides, weighted by eq(rho, i).
    Stride(stride::Rows),
    /// Multilinearization of eq(x,u) eq(y,u) on Boolean u.
    Pair(Vec<F>, Vec<F>),
    Lt(Vec<F>),
}
impl Factor {
    fn public(&self, r: &[F]) -> Option<F> {
        Some(match self {
            Self::W(_) | Self::Limbs(_) => return None,
            Self::Eq(x) => eq(r, x),
            Self::Stride(v) => v.eval(r, &mut Default::default()),
            Self::Select(weights) => weights
                .iter()
                .fold(F::ZERO, |v, &(i, k)| v.add(k.mul(at(r, i)))),
            Self::Projected(weights) => {
                F::sum_products(weights.iter().enumerate().map(|(i, &k)| (k, at(r, i))))
            }
            Self::Lt(t) => less(r, t),
            Self::Pair(x, y) => r.iter().zip(x).zip(y).fold(F::ONE, |v, ((&a, &b), &c)| {
                v.mul(
                    a.mul(b)
                        .mul(c)
                        .add(F::ONE.sub(a).mul(F::ONE.sub(b)).mul(F::ONE.sub(c))),
                )
            }),
        })
    }
}
pub struct Term {
    pub t: usize,
    pub coeff: F,
    pub factors: Vec<Factor>,
}
pub enum Target {
    Coverage,
    Start,
    End,
    Rom(usize, Vec<F>),
    Memory(usize, usize),
}
pub struct Index<'a> {
    pub t: usize,
    pub addr: &'a [Chunk],
    pub weight: Factor,
    pub target: Target,
    pub coeff: F,
}
pub struct Read {
    pub offset: usize,
    pub pt: Vec<F>,
    pub coeff: F,
}

pub enum Query<'a> {
    Rom(usize, usize, &'a [F]),
    Virtual(usize, &'a [F]),
    Memory(usize, usize, &'a [F]),
    /// MLE of factor j of term i at the just-completed sumcheck point.
    At(usize, usize),
    Partial(&'a Opening, usize),
}
pub enum Work<'a> {
    Index(&'a [Index<'a>], &'a [F]),
    Address(usize, &'a [Read]),
    Time,
    Rows(&'a [Term]),
    Projection(&'a Bin1, &'a [F], &'a [F], &'a [Row]),
}
pub trait Channel {
    fn value(&mut self, q: Query<'_>) -> Option<F>;
    fn start(&mut self, work: Work<'_>) -> Option<()>;
    fn round(&mut self, d: usize) -> Option<Vec<F>>;
    /// A channel with a fixed-size grid can reuse the previous round's storage.
    fn round_reusing(&mut self, d: usize, _grid: Vec<F>) -> Option<Vec<F>> {
        self.round(d)
    }
    /// A prover may derive an endpoint from the previous unmasked claim.
    /// Readers always consume the full grid.
    fn round_with_claim(&mut self, d: usize, grid: Vec<F>, _claim: Option<F>) -> Option<Vec<F>> {
        self.round_reusing(d, grid)
    }
    fn bind(&mut self, x: F);
}
mod mask;
pub use crate::hiding::{Aff, Ledger};
pub use mask::{Reduced, Session};
/// Lagrange interpolation at `0..=d` with precomputed factorial inverses (`0` `pow60` calls for `d <= 12`).
const fn inv_factorials() -> [u64; 13] {
    let mut fact = [1u64; 13];
    let mut i = 1;
    while i < 13 {
        fact[i] = spliff_core::field::mul60(fact[i - 1], i as u64);
        i += 1;
    }
    let mut inv = [1u64; 13];
    inv[12] = pow60(fact[12], P60 - 2);
    let mut j = 12;
    while j > 0 {
        inv[j - 1] = spliff_core::field::mul60(inv[j], j as u64);
        j -= 1;
    }
    inv
}
const INV_FACT: [u64; 13] = inv_factorials();

/// After absorption the grid doubles as Lagrange scratch for large degrees.
pub(crate) fn interpolate(y: &mut [F], x: F) -> F {
    use spliff_core::field::mul60;
    // Newton's quadratic needs no prefix scratch in the Twist address loop.
    if let [a, b, c] = *y {
        let slope = b.sub(a);
        let quadratic = c.sub(b).sub(slope).scale(P60.div_ceil(2));
        return a.add(x.mul(slope.add(x.sub(F::ONE).mul(quadratic))));
    }
    let d = y.len() - 1;
    let mut local = [F::ZERO; INV_FACT.len()];
    let terms = if d < INV_FACT.len() {
        let terms = &mut local[..=d];
        for (i, v) in terms.iter_mut().enumerate() {
            *v = y[i].scale(mul60(INV_FACT[i], INV_FACT[d - i]));
        }
        terms
    } else {
        // Apply 1/i! and 1/(d-i)! from opposite ends with one inversion.
        let factorial = (1..=d).fold(1, |a, i| mul60(a, i as u64));
        let mut inv = pow60(factorial, P60 - 2);
        for i in (2..=d).rev() {
            y[i] = y[i].scale(inv);
            y[d - i] = y[d - i].scale(inv);
            inv = mul60(inv, i as u64);
        }
        y
    };
    let mut prefix = F::ONE;
    for (i, v) in terms.iter_mut().enumerate() {
        *v = v.mul(prefix);
        prefix = prefix.mul(x.sub(F::from_scalar(i as u64)));
    }
    let mut suffix = F::ONE;
    let mut result = F::ZERO;
    for (i, &v) in terms.iter().enumerate().rev() {
        let term = v.mul(suffix);
        result = if (d - i) % 2 == 0 {
            result.add(term)
        } else {
            result.sub(term)
        };
        suffix = suffix.mul(x.sub(F::from_scalar(i as u64)));
    }
    result
}
pub fn row_log(l: &Layout, t: usize) -> usize {
    bits(l.n[t]).max(bits(l.k))
}
pub fn non_linear(s: &SrelBundle) -> bool {
    s.has_link_protocol()
        || !s.twist_memories.is_empty()
        || s.shout_roms.iter().any(|r| r.addr_chunks.len() > 1)
}
/// Chunkwise MLE. Above the address width, the pointer is zero
/// extended. Above the index cube its entries are dropped, so they
/// cannot contribute to coverage. Only the low chunk sees the offset.
pub fn pointer(addr: &[Chunk], r: &[F], shift: usize) -> (F, Vec<Factor>) {
    let mut pos = 0usize;
    let mut parts = vec![];
    for (i, c) in addr.iter().enumerate() {
        let w = c.log_width as usize;
        let lo = pos.min(r.len());
        pos += w;
        let tab = eq_table(&r[lo..pos.min(r.len())]);
        let offset = if i == 0 { shift } else { 0 };
        let form = tab
            .iter()
            .skip(offset)
            .enumerate()
            .map(|(v, &k)| (c.base_wire as usize + v, k))
            .collect();
        parts.push(Factor::W(form));
    }
    if parts.is_empty() {
        parts.push(Factor::W(vec![(1, F::ONE)]))
    }
    (at(&r[pos.min(r.len())..], 0), parts)
}
fn index(
    s: &SrelBundle,
    l: &Layout,
    tau: &[F],
    tr: &mut Transcript,
    sess: &mut Session<'_>,
    rows: &mut Vec<Term>,
    mems: &mut [Vec<(Read, Aff)>],
    outputs: &mut [Vec<Aff>],
    operands: &mut Vec<Aff>,
) -> Option<Aff> {
    let zeta = point(tr, b"cycle", l.index_bits);
    let mut expected = Aff::public(lt_prefix_e4(l.total, &zeta));
    let mut terms = vec![];
    if let Some(hw) = &s.hotwire {
        if let Some(first) = hw.regions.first() {
            let gamma = point(tr, b"state", first.2.len());
            for (id, addr, start, end) in &hw.regions {
                let t = *id as usize;
                terms.push(Index {
                    t,
                    addr,
                    weight: Factor::W(vec![(1, F::ONE)]),
                    target: Target::Coverage,
                    coeff: F::ONE,
                });
                if !gamma.is_empty() {
                    for (w, target) in [(start, Target::Start), (end, Target::End)] {
                        let weight = Factor::W(
                            w.iter()
                                .zip(&gamma)
                                .map(|(&i, &c)| (i as usize, c))
                                .collect(),
                        );
                        terms.push(Index {
                            t,
                            addr,
                            weight,
                            target,
                            coeff: F::ONE,
                        });
                    }
                }
            }
            for (i, v) in hw.virtual_reads.iter().enumerate() {
                let t = v.source_table as usize;
                let addr = &hw.regions.iter().find(|r| r.0 == v.source_table)?.1;
                let pt = &tau[..row_log(l, t)];
                let read = sess.send(tr, Query::Virtual(i, pt))?;
                let coeff = tr.draw_e4(b"operand");
                expected = expected.add(&read.clone().scale(coeff));
                operands.push(read);
                terms.push(Index {
                    t,
                    addr,
                    weight: Factor::Eq(pt.to_vec()),
                    target: Target::Memory(v.target_space as usize, l.shifts[i]),
                    coeff,
                });
            }
        }
    }
    for (i, rom) in s
        .shout_roms
        .iter()
        .enumerate()
        .filter(|(_, r)| r.addr_chunks.len() > 1)
    {
        let t = rom.reader_table as usize;
        let pt = &tau[..row_log(l, t)];
        let mut mix = vec![];
        for j in 0..rom.value_cols.len() {
            let read = sess.send(tr, Query::Rom(i, j, pt))?;
            let a = tr.draw_e4(b"rom-output");
            expected = expected.add(&read.clone().scale(a));
            outputs[i].push(read);
            mix.push(a);
        }
        terms.push(Index {
            t,
            addr: &rom.addr_chunks,
            weight: Factor::Eq(pt.to_vec()),
            target: Target::Rom(i, mix),
            coeff: F::ONE,
        });
    }
    if terms.is_empty() {
        return Some(Aff::default());
    }
    let hidden = sess.masked()
        && terms
            .iter()
            .any(|term| matches!(term.target, Target::Memory(..)));
    let mut st = sess.reduce(
        tr,
        Work::Index(&terms, &zeta),
        expected,
        l.index_bits,
        2,
        if hidden { 3 } else { 0 },
    )?;
    // An operand read multiplies two hidden evaluations, the histogram of
    // its source rows and the memory value. Both leave under the masking
    // variable, and their product is taken on the sent values.
    let mut products = F::ZERO;
    let mut operand_reads = vec![];
    if hidden {
        let mut parts = vec![];
        for (j, term) in terms.iter().enumerate() {
            let Target::Memory(i, offset) = term.target else {
                continue;
            };
            let n = row_log(l, s.twist_memories[i].accessor_table as usize);
            let h = sess.truth(Query::At(j, 0))?;
            let y = sess.truth(Query::Memory(i, offset, &st.r[..n]))?;
            let scale = term.coeff.mul(at(&st.r[n..], 0));
            parts.push((scale, [sess.alloc(), sess.alloc()], [h, y]));
        }
        let end = sess.current(&st)?;
        let x = sess.extra_grid(tr, &mut st, 3, |pads, grid| {
            let mut public = end;
            for &(scale, [a, b], [h, y]) in &parts {
                public = public.sub(scale.mul(h).mul(y));
                let (a, b) = (*pads.get(a as usize)?, *pads.get(b as usize)?);
                for (t, g) in grid.iter_mut().enumerate() {
                    let keep = sub60(1, t as u64);
                    let h = h.scale(keep).add(a.scale(t as u64));
                    let y = y.scale(keep).add(b.scale(t as u64));
                    *g = g.add(scale.mul(h).mul(y));
                }
            }
            for (t, g) in grid.iter_mut().enumerate() {
                *g = g.add(public).scale(sub60(1, t as u64));
            }
            Some(())
        })?;
        for (scale, [a, b], [h, y]) in parts {
            let (sent_h, h) = sess.blind(tr, x, a, h)?;
            let (sent_y, y) = sess.blind(tr, x, b, y)?;
            products = products.add(scale.mul(sent_h).mul(sent_y));
            operand_reads.push((h, y));
        }
    }
    let (mut r, mut claim) = sess.finish(st)?;
    if hidden {
        // What remains is the sum of the terms with public targets.
        let x = r.pop()?;
        claim = claim
            .scale(F::ONE.sub(x).inv()?)
            .add_public(F::ZERO.sub(products));
    }
    let mut operand_reads = operand_reads.into_iter();
    let coverage = eq(&zeta, &r);
    // The IR exposes adjacent states, without public endpoints.
    let start = coverage.sub(at(&r, 0).mul(at(&zeta, 0)));
    let end = at(&r, l.total.saturating_sub(1))
        .mul(at(&zeta, l.total))
        .sub(shifted(&r, &zeta));
    let mut states = vec![Linear::new(); s.tables.len()];
    for term in terms {
        let val = match term.target {
            Target::Coverage => coverage,
            Target::Start => start,
            Target::End => end,
            Target::Rom(i, mix) => {
                let rom = &s.shout_roms[i];
                let w = rom.log_entries as usize;
                let v = rom::evaluate(&rom.value_cols, &mix, &r[..w]);
                v.mul(at(&r[w..], 0))
            }
            Target::Memory(i, offset) => {
                let n = row_log(l, s.twist_memories[i].accessor_table as usize);
                let read = Read {
                    pt: r[..n].to_vec(),
                    offset,
                    coeff: F::ZERO,
                };
                if hidden {
                    // The histogram at r is a row claim of its own.
                    let (h, y) = operand_reads.next()?;
                    mems[i].push((read, y));
                    let coin = tr.draw_e4(b"operand-rows");
                    claim = claim.add(&h.scale(coin));
                    let (scale, mut factors) = pointer(term.addr, &r, 0);
                    factors.push(term.weight);
                    rows.push(Term {
                        t: term.t,
                        coeff: scale.mul(coin),
                        factors,
                    });
                    continue;
                }
                let y = sess.send(tr, Query::Memory(i, offset, &read.pt))?;
                let val = y.c.mul(at(&r[n..], 0));
                mems[i].push((read, y));
                val
            }
        };
        // The three state histograms now have public coefficients,
        // so combine their linear forms before multiplying the cycle
        // chunks. A region incurs one pointer product on the row side.
        if let Factor::W(form) = term.weight {
            states[term.t].extend(form.into_iter().map(|(i, w)| (i, w.mul(val))));
            continue;
        }
        let (scale, mut factors) = pointer(term.addr, &r, 0);
        factors.push(term.weight);
        rows.push(Term {
            t: term.t,
            coeff: scale.mul(val).mul(term.coeff),
            factors,
        });
    }
    if let Some(hw) = &s.hotwire {
        for (id, addr, ..) in &hw.regions {
            let t = *id as usize;
            let (coeff, mut factors) = pointer(addr, &r, 0);
            factors.push(Factor::W(core::mem::take(&mut states[t])));
            rows.push(Term { t, coeff, factors });
        }
    }
    Some(claim)
}

fn twist(
    s: &SrelBundle,
    l: &Layout,
    tau: &[F],
    tr: &mut Transcript,
    sess: &mut Session<'_>,
    rows: &mut Vec<Term>,
    mut mems: Vec<Vec<(Read, Aff)>>,
    outputs: &mut Vec<Aff>,
) -> Option<Aff> {
    let mut claim = Aff::default();
    for (i, mem) in s.twist_memories.iter().enumerate() {
        let t = mem.accessor_table as usize;
        let n = row_log(l, t);
        let pt = tau[..n].to_vec();
        let x = sess.send(tr, Query::Memory(i, 0, &pt))?;
        outputs.push(x.clone());
        mems[i].push((
            Read {
                pt,
                offset: 0,
                coeff: F::ZERO,
            },
            x,
        ));
        let mut expected = Aff::default();
        let mut reads = vec![];
        for (mut read, val) in mems[i].drain(..) {
            read.coeff = tr.draw_e4(b"read");
            expected = expected.add(&val.scale(read.coeff));
            reads.push(read);
        }
        // At x, A(x,u) is the weighted sum of access indicators.
        // V(x,u) = sum_{v<u} Δ(v) E(x,addr(v)), zero-initialized.
        let st = sess.reduce(
            tr,
            Work::Address(i, &reads),
            expected,
            width(&mem.addr_chunks),
            2,
            0,
        )?;
        let (x, c) = sess.finish(st)?;
        let hidden = sess.masked();
        let mut st = sess.reduce(tr, Work::Time, c, n, 2, if hidden { 3 } else { 0 })?;
        let (time, a, v) = if hidden {
            // The product of the two final evaluations is checked on the
            // values sent under the masking variable.
            let values = [sess.truth(Query::At(0, 0))?, sess.truth(Query::At(0, 1))?];
            let pads = [sess.alloc(), sess.alloc()];
            let t = sess.extra_product(tr, &mut st, values, pads)?;
            let (sent_a, a) = sess.blind(tr, t, pads[0], values[0])?;
            let (sent_v, v) = sess.blind(tr, t, pads[1], values[1])?;
            let (mut time, end) = sess.finish(st)?;
            time.pop()?;
            let product = F::ONE.sub(t).mul(sent_a).mul(sent_v);
            sess.oblige(tr, &end.add_public(F::ZERO.sub(product)))?;
            (time, a, v)
        } else {
            let (time, c) = sess.finish(st)?;
            let a = sess.send(tr, Query::At(0, 0))?;
            let v = sess.send(tr, Query::At(0, 1))?;
            if a.c.mul(v.c) != c.c {
                return None;
            }
            (time, a, v)
        };
        let ra = tr.draw_e4(b"read-pointer");
        let rv = tr.draw_e4(b"prefix-value");
        claim = claim.add(&a.scale(ra)).add(&v.scale(rv));
        // Offsets share all upper chunks. Group equal row weights by
        // combining their low forms before making the product.
        let mut groups: Vec<(Vec<F>, Linear)> = vec![];
        let (_, ptr) = pointer(&mem.addr_chunks, &x, 0);
        let Factor::W(low) = &ptr[0] else {
            return None;
        };
        for read in reads {
            // Only the weights move with the offset. The first destination
            // is still the low chunk's base wire.
            let shifted = low.iter().zip(low.iter().skip(read.offset))
                .map(|(&(i, _), &(_, c))| (i, c.mul(read.coeff)));
            if let Some((_, form)) = groups.iter_mut().find(|(pt, _)| *pt == read.pt) {
                form.extend(shifted);
            } else {
                groups.push((read.pt, shifted.collect()));
            }
        }
        for (pt, low) in groups {
            let mut factors = Vec::with_capacity(ptr.len() + 1);
            factors.push(Factor::W(low));
            factors.extend_from_slice(&ptr[1..]);
            factors.push(Factor::Pair(time.clone(), pt));
            rows.push(Term {
                t,
                coeff: ra,
                factors,
            });
        }
        let mut factors = ptr;
        factors.push(Factor::W(
            mem.delta_wires
                .iter()
                .map(|&(i, c)| (i as usize, F::from_scalar(signed60(c.into()))))
                .collect(),
        ));
        factors.push(Factor::Lt(time));
        rows.push(Term {
            t,
            coeff: rv,
            factors,
        });
    }
    Some(claim)
}

mod fixed;
mod stride;

// Batch fixed copies, constants and read consumers into the same row
// sumcheck as the producers. Each fixed row has an equality selector,
// each read uses the original random row point. Coins are drawn only
// after the prover has supplied all virtual evaluations.
fn bindings(
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    tau: &[F],
    roms: &[Vec<Aff>],
    memories: &[Aff],
    operands: &[Aff],
    rows: &mut Vec<Term>,
) -> Option<Aff> {
    use alloc::collections::BTreeMap;
    let Some(hw) = &s.hotwire else {
        return Some(Aff::default());
    };
    let mut grouped = BTreeMap::<(usize, Option<u32>), Limbs>::new();
    let mut columns = BTreeMap::<(usize, u32, u32), Selectors>::new();
    // All reads have been absorbed. There is no intervening prover
    // message, even when fixed bindings alternate with read consumers.
    // Only the fixed limbs share this XOF. Other challenges keep their tags.
    let mut repeated = stride::Builder::new(&hw.bindings, tr);
    let mut remaining = 1024usize;
    let batch = hw.bindings.iter().any(|link| {
        let bits = match *link {
            WireLink::Copy(_, _, n) | WireLink::CopyStride(_, _, n, ..) => usize::from(n),
            WireLink::Pin(_, n, _) | WireLink::PinStride(_, n, ..) => usize::from(n),
            _ => return false,
        };
        remaining = remaining.saturating_sub(bits.div_ceil(32));
        remaining == 0
    });
    let mut coins = batch.then(|| fixed::Coins::new(tr));
    let mut expected = Aff::default();
    for &link in &hw.bindings {
        let (a, other, bits) = match link {
            WireLink::CopyStride(..) | WireLink::PinStride(..) => {
                expected = expected.add_public(repeated.push(link, || match &mut coins {
                    Some(stream) => stream.next(),
                    None => tr.draw_e4(b"fixed-tie"),
                })?);
                continue;
            }
            WireLink::Copy(a, b, n) => (a, Some(b), u32::from(n)),
            WireLink::Pin(a, n, _) => (a, None, u32::from(n)),
            WireLink::Product {
                table,
                a,
                b,
                out,
                a_bits,
                b_bits,
            } => {
                // The product lookup factors into two unsigned linear forms.
                // Sum eq(tau,u) * (A(u) B(u) - P(u)) over Boolean rows u.
                // Multiplying the two evaluations at tau would mix rows.
                let t = usize::from(table);
                let coin = tr.draw_e4(b"product-tie");
                let operand = |wire, bits: u8| {
                    let mut form = Limbs::new();
                    limb(&mut form, wire, bits.into(), F::ONE);
                    Factor::Limbs(form)
                };
                rows.push(Term {
                    t,
                    coeff: coin,
                    factors: vec![
                        Factor::Eq(tau[..row_log(l, t)].to_vec()),
                        operand(a, a_bits),
                        operand(b, b_bits),
                    ],
                });
                limb(
                    grouped.entry((t, None)).or_default(),
                    out,
                    u32::from(a_bits) + u32::from(b_bits),
                    F::ZERO.sub(coin),
                );
                continue;
            }
            WireLink::Xor { table, a, b, out, bits } => {
                // Batch 2*a*b - a - b + out with an independent coin per
                // bit. The product and linear terms use the same row point.
                let t = usize::from(table);
                let linear = grouped.entry((t, None)).or_default();
                for j in 0..u32::from(bits) {
                    let coin = tr.draw_e4(b"xor-tie");
                    rows.push(Term {
                        t,
                        coeff: coin.add(coin),
                        factors: vec![
                            Factor::Eq(tau[..row_log(l, t)].to_vec()),
                            Factor::W(vec![((a + j) as usize, F::ONE)]),
                            Factor::W(vec![((b + j) as usize, F::ONE)]),
                        ],
                    });
                    limb(linear, a + j, 1, F::ZERO.sub(coin));
                    limb(linear, b + j, 1, F::ZERO.sub(coin));
                    limb(linear, out + j, 1, coin);
                }
                continue;
            }
            WireLink::Rom(i, j, w, n) => {
                let v = roms.get(i as usize)?.get(j as usize)?;
                let t = s.shout_roms[i as usize].reader_table;
                let coin = tr.draw_e4(b"shout-tie");
                expected = expected.add(&v.clone().scale(coin));
                limb(
                    grouped.entry((t as usize, None)).or_default(),
                    w,
                    n.into(),
                    coin,
                );
                continue;
            }
            WireLink::Memory(i, w, n) => {
                let t = s.twist_memories[i as usize].accessor_table;
                let coin = tr.draw_e4(b"twist-tie");
                expected = expected.add(&memories.get(i as usize)?.clone().scale(coin));
                limb(
                    grouped.entry((t as usize, None)).or_default(),
                    w,
                    n.into(),
                    coin,
                );
                continue;
            }
            WireLink::Virtual { read_index, dst: Port(t, 0, w), bits } => {
                let coin = tr.draw_e4(b"operand-tie");
                expected =
                    expected.add(&operands.get(read_index as usize)?.clone().scale(coin));
                limb(grouped.entry((t as usize, None)).or_default(), w, bits.into(), coin);
                continue;
            }
            WireLink::Virtual { .. } => return None,
            WireLink::UniformColumns => continue,
        };
        for off in (0..bits).step_by(32) {
            let n = (bits - off).min(32);
            let coin = match &mut coins {
                Some(stream) => stream.next(),
                None => tr.draw_e4(b"fixed-tie"),
            };
            let mut add = |Port(t, r, w), weight| {
                let t = t as usize;
                // Transpose tall tables. A distinct equality polynomial
                // per row would give quadratic prover space and time.
                if l.n[t] >= 64 {
                    columns
                        .entry((t, w + off, n))
                        .or_default()
                        .push((r as usize, weight));
                } else {
                    limb(grouped.entry((t, Some(r))).or_default(), w + off, n, weight);
                }
            };
            add(a, coin);
            if let Some(b) = other {
                add(b, F::ZERO.sub(coin));
            } else if let WireLink::Pin(_, _, value) = link {
                expected = expected.add_public(coin.scale((value >> off) & ((1 << n) - 1)));
            }
        }
    }
    repeated.append(rows);
    for ((t, w, n), selectors) in columns {
        let mut form = Limbs::new();
        limb(&mut form, w, n, F::ONE);
        rows.push(Term {
            t,
            coeff: F::ONE,
            factors: vec![Factor::Select(selectors), Factor::Limbs(form)],
        });
    }
    for ((t, row), form) in grouped {
        let n = row_log(l, t);
        let point = match row {
            None => tau[..n].to_vec(),
            Some(r) => (0..n)
                .map(|j| F::from_scalar(u64::from(r >> j & 1)))
                .collect(),
        };
        rows.push(Term {
            t,
            coeff: F::ONE,
            factors: vec![Factor::Eq(point), Factor::Limbs(form)],
        });
    }
    Some(expected)
}

fn limb(form: &mut Limbs, base: u32, bits: u32, weight: F) {
    form.push((base as usize, bits as usize, weight));
}

pub struct Opening {
    pub r: Vec<F>,
    pub weights: Vec<Vec<F>>,
    /// Sent partials. Subtract pad `z_pad + a` from `z[a]` to recover
    /// the underlying partial in the hiding transcript.
    pub z: Vec<F>,
    pub z_pad: usize,
}
/// Public transpose of all terminal forms, with one scalar per physical
/// wire coordinate (shared across all K columns).
impl Opening {
    pub fn visit(&self, l: &Layout, mut f: impl FnMut(usize, F)) {
        let low = bits(l.k);
        for (t, ws) in self.weights.iter().enumerate() {
            let high = eq_table(&self.r[low..row_log(l, t)]);
            for (i, &v) in ws.iter().enumerate().filter(|x| *x.1 != F::ZERO) {
                for (p, &e) in high.iter().take(l.n[t].div_ceil(l.k)).enumerate() {
                    f(l.offsets[t] + p * ws.len() + i, e.mul(v));
                }
            }
        }
    }
    pub fn tie(&self, l: &Layout, alpha: &[Row], z: &[Row]) -> Option<()> {
        let mut lhs = [F::ZERO; TAU];
        self.visit(l, |i, w| {
            for j in 0..TAU {
                lhs[j] = lhs[j].add(w.scale(signed60(z[i][j].into())));
            }
        });
        for (a, &v) in self.z.iter().enumerate() {
            for j in 0..TAU {
                lhs[j] = lhs[j].sub(v.scale(signed60(alpha[a][j].into())));
            }
        }
        (lhs == [F::ZERO; TAU]).then_some(())
    }
}
/// Clear transcript, for the explicit SPLL60 response and receipts
/// whose commitments do not hide the witness either.
pub fn links(
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    io: &mut dyn Channel,
) -> Option<Opening> {
    run(s, l, tr, &mut Session::clear(io), None)
}

/// Hiding transcript. Afterwards `sess.ledger` holds one linear equation
/// on the first `sess.pads()` committed pads. It and the partials behind
/// `Opening::z` remain to be tied to the commitment by the caller.
pub fn links_hiding(
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    sess: &mut Session<'_>,
) -> Option<Opening> {
    projected_links(s, l, tr, sess, None)
}

/// One two's-complement port with a public coefficient per live row.
pub struct SignedColumn {
    pub table: usize,
    pub wire: usize,
    pub bits: usize,
    pub weights: Vec<F>,
}

/// A verifier-defined linear claim on the same witness as the Hotwire
/// links. Domain, public parameters and row order must be bound by the
/// application key and statement. Only the coins depend on the first root.
pub trait Projection {
    fn columns(&self) -> usize;
    /// Opt in to the linked K = 1024 schedule for this public shape.
    fn wide_panels(&self) -> bool {
        false
    }
    fn draw(&self, tr: &mut Transcript) -> Option<(Vec<SignedColumn>, F)>;
}

pub fn projected_links(
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    sess: &mut Session<'_>,
    projection: Option<&dyn Projection>,
) -> Option<Opening> {
    if !sess.masked() {
        return None;
    }
    run(s, l, tr, sess, projection)
}

/// Pads consumed by the hiding transcript. The schedule depends on the
/// relation and the layout only, never on a message.
pub fn pad_count(s: &SrelBundle, l: &Layout) -> Option<usize> {
    let mut tr = Transcript::new(&[0; 32], &[0; 32]);
    Session::count(|sess| run(s, l, &mut tr, sess, None).map(|_| ()))
}

fn run(
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    sess: &mut Session<'_>,
    projection: Option<&dyn Projection>,
) -> Option<Opening> {
    let mut timer = crate::profile::Span::new("link_index");
    let hidden = sess.masked();
    if hidden {
        tr.absorb_bytes(b"links/e4/hiding/v1", &[]);
    } else {
        tr.absorb_bytes(b"links/e4/v1", &[]);
    }
    let tau = point(tr, b"tau", l.row_bits);
    let mut rows = vec![];
    let mut memories: Vec<Vec<(Read, Aff)>> = (0..s.twist_memories.len()).map(|_| vec![]).collect();
    let mut roms = vec![vec![]; s.shout_roms.len()];
    let mut reads = vec![];
    let mut operands = vec![];
    let claim = index(
        s,
        l,
        &tau,
        tr,
        sess,
        &mut rows,
        &mut memories,
        &mut roms,
        &mut operands,
    )?;
    timer.next("link_twist");
    let claim = claim.add(&twist(
        s, l, &tau, tr, sess, &mut rows, memories, &mut reads,
    )?);
    timer.next("link_bindings");
    let claim = claim.add(&bindings(
        s, l, tr, &tau, &roms, &reads, &operands, &mut rows,
    )?);
    let degree = rows.iter().map(|row| row.factors.len()).max()?;
    let mut claim = claim;
    if let Some(projection) = projection {
        // Each new term has one public selector and one masked opening.
        // This preserves the round degree and costs one extra pad per port.
        if degree < 2 || !hidden {
            return None;
        }
        tr.absorb_bytes(b"links/signed-projection/v1", &[]);
        let (columns, target) = projection.draw(tr)?;
        if columns.len() != projection.columns() {
            return None;
        }
        claim = claim.add_public(target);
        for SignedColumn {
            table: t,
            wire,
            bits,
            weights,
        } in columns
        {
            if weights.len() != *l.n.get(t)?
                || !(1..=59).contains(&bits)
                || wire.checked_add(bits)? > s.tables.get(t)?.num_wires as usize
            {
                return None;
            }
            rows.push(Term {
                t,
                coeff: F::ONE,
                factors: vec![
                    Factor::Projected(alloc::sync::Arc::new(weights)),
                    Factor::Limbs(vec![
                        (wire, bits, F::ONE),
                        (wire + bits - 1, 1, F::from_scalar(P60 - (1 << bits))),
                    ]),
                ],
            });
        }
    }
    let mut st = sess.reduce_rows(
        tr,
        &mut rows,
        claim,
        l.row_bits,
        degree,
        if hidden { degree + 1 } else { 0 },
    )?;
    // All fixed links of a given table height use the same row point.
    // A full bank XOF trace can cross 2^19 rows. Cache its dense
    // selectors too. All heights together use < 2^21 E4s (64 MiB).
    timer.next("link_selectors");
    let mut selectors = vec![None; st.r.len() + 1];
    let mut strides = Default::default();
    // Each term's coefficient and public factors at the row point, and
    // the positions of its witness factors in sending order.
    let mut scales = Vec::with_capacity(rows.len());
    let mut opened = vec![];
    for (i, row) in rows.iter().enumerate() {
        let r = &st.r;
        let n = row_log(l, row.t);
        let mut term = row.coeff.mul(at(&r[n..], 0));
        for (j, factor) in row.factors.iter().enumerate() {
            let x = if matches!(factor, Factor::W(_) | Factor::Limbs(_)) {
                opened.push((i, j));
                continue;
            } else if let Factor::Stride(v) = factor {
                v.eval(&r[..n], &mut strides)
            } else if let Factor::Projected(weights) = factor {
                if sess.proving() {
                    sess.truth(Query::At(i, j))?
                } else if n <= 20 {
                    let table = selectors[n].get_or_insert_with(|| eq_table(&r[..n]));
                    F::sum_products(weights.iter().copied().zip(table.iter().copied()))
                } else {
                    factor.public(&r[..n])?
                }
            } else if let Factor::Select(weights) = factor {
                if n <= 20
                    && (n <= 12 || selectors[n].is_some() || weights.len() >= (1usize << n) / 4)
                {
                    let table = selectors[n].get_or_insert_with(|| eq_table(&r[..n]));
                    if weights.iter().any(|&(i, _)| i >= table.len()) {
                        return None;
                    }
                    F::sum_products(weights.iter().map(|&(i, k)| (k, table[i])))
                } else {
                    factor.public(&r[..n])?
                }
            } else {
                factor.public(&r[..n])?
            };
            term = term.mul(x);
        }
        scales.push(term);
    }
    timer.next("link_open");
    let mut forms = Vec::with_capacity(opened.len());
    let total = |scales: &[F]| scales.iter().fold(F::ZERO, |a, &b| a.add(b));
    let r = if hidden {
        // Each witness factor leaves as (1 - x) v + x pad for the masking
        // variable x, and the summand carries the factor 1 - X.
        let mut values = Vec::with_capacity(opened.len());
        for &(i, j) in &opened {
            values.push((sess.truth(Query::At(i, j))?, sess.alloc()));
        }
        let x = sess.extra_grid(tr, &mut st, degree + 1, |pads, grid| {
            // Opened factors are in row order, so each term can be
            // finished before the next one without copying all scales.
            for (t, dst) in grid.iter_mut().enumerate() {
                let t = t as u64;
                let keep = sub60(1, t);
                let mut sum = F::ZERO;
                let mut pos = 0;
                for (i, &scale) in scales.iter().enumerate() {
                    let mut term = scale;
                    while pos < opened.len() && opened[pos].0 == i {
                        let (v, k) = values[pos];
                        let pad = pads.get(k as usize)?.scale(t);
                        term = term.mul(v.scale(keep).add(pad));
                        pos += 1;
                    }
                    sum = sum.add(term);
                }
                *dst = sum.scale(keep);
            }
            Some(())
        })?;
        for (&(i, j), (v, k)) in opened.iter().zip(values) {
            let (sent, v) = sess.blind(tr, x, k, v)?;
            scales[i] = scales[i].mul(sent);
            forms.push((rows[i].t, &rows[i].factors[j], v));
        }
        let (mut r, end) = sess.finish(st)?;
        r.pop()?;
        let sum = total(&scales).mul(F::ONE.sub(x));
        sess.oblige(tr, &end.add_public(F::ZERO.sub(sum)))?;
        r
    } else {
        let (r, end) = sess.finish(st)?;
        for &(i, j) in &opened {
            let x = sess.send(tr, Query::At(i, j))?;
            scales[i] = scales[i].mul(x.c);
            forms.push((rows[i].t, &rows[i].factors[j], x));
        }
        if total(&scales) != end.c {
            return None;
        }
        r
    };
    timer.next("link_wires");
    let mut op = Opening {
        r,
        weights: s
            .tables
            .iter()
            .map(|t| vec![F::ZERO; t.num_wires as usize])
            .collect(),
        z: vec![],
        z_pad: 0,
    };
    let mut rhs = Aff::default();
    let mut ordinary = Vec::new();
    let mut runs = vec![false; s.tables.len()];
    for (t, factor, x) in forms {
        let mix = tr.draw_e4(b"column-batch");
        rhs = rhs.add(&x.scale(mix));
        match factor {
            Factor::Limbs(limbs) => {
                runs[t] = true;
                fixed::scatter(&mut op.weights[t], limbs, mix);
            }
            Factor::W(form) => ordinary.push((t, form, mix)),
            _ => unreachable!(),
        }
    }
    for (weights, used) in op.weights.iter_mut().zip(runs) {
        if used {
            fixed::expand(weights);
        }
    }
    for (t, form, mix) in ordinary {
        for &(i, w) in form {
            op.weights[t][i] = op.weights[t][i].add(mix.mul(w));
        }
    }
    // Send the partials before any alpha coins: in the clear, or each
    // under its own pad.
    timer.next("link_partials");
    op.z_pad = sess.pads();
    let mut lhs = Aff::default();
    for (a, e) in eq_table(&op.r[..bits(l.k)]).into_iter().enumerate() {
        let z = sess.send(tr, Query::Partial(&op, a))?;
        op.z.push(z.c);
        lhs = lhs.add(&z.scale(e));
    }
    sess.oblige(tr, &lhs.sub(&rhs))?;
    Some(op)
}

pub fn projection(
    io: &mut dyn Channel,
    tr: &mut Transcript,
    j: &Bin1,
    y: &[i32],
    alpha: &[Row],
    z: &[Row],
) -> Option<()> {
    let eta = point(tr, b"projection-output", R);
    let beta = point(tr, b"projection-column", TAU);
    let mut claim = F::ZERO;
    for (a, col) in alpha.iter().zip(y.chunks_exact(R)) {
        let weight = beta
            .iter()
            .zip(a)
            .fold(F::ZERO, |v, (&x, &k)| v.add(x.scale(signed60(k.into()))));
        let value = eta
            .iter()
            .zip(col)
            .fold(F::ZERO, |v, (&x, &k)| v.add(x.scale(signed60(k.into()))));
        claim = claim.add(weight.mul(value));
    }
    let mut sess = Session::clear(io);
    let st = sess.reduce(
        tr,
        Work::Projection(j, &eta, &beta, z),
        Aff::public(claim),
        bits(z.len()),
        2,
        0,
    )?;
    let (r, c) = sess.finish(st)?;
    let c = c.c;
    let left = j.evaluate(&eta, &r)?;
    let mut right = F::ZERO;
    for (e, row) in eq_table(&r).iter().zip(z) {
        let v = beta
            .iter()
            .zip(row)
            .fold(F::ZERO, |a, (&b, &x)| a.add(b.scale(signed60(x.into()))));
        right = right.add(e.mul(v));
    }
    (left.mul(right) == c).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projected_factor_matches_row_selectors() {
        let mut tr = Transcript::new(&[9; 32], &[4; 32]);
        let r = point(&mut tr, b"point", 8);
        let table = eq_table(&r);
        for n in [1, 16, 187, 256] {
            let weights = point(&mut tr, b"weights", n);
            let mut selectors = Selectors::default();
            for (i, &x) in weights.iter().enumerate() {
                selectors.push((i, x));
            }
            let value = F::sum_products(weights.iter().copied().zip(table.iter().copied()));
            let projected = Factor::Projected(alloc::sync::Arc::new(weights));
            assert_eq!(projected.public(&r), Some(value));
            assert_eq!(Factor::Select(selectors).public(&r), Some(value));
        }
    }

    #[test]
    fn cycle_and_time_weights_match_enumeration() {
        let mut tr = Transcript::new(&[0; 32], &[3; 32]);
        for n in 0..=8 {
            let x = point(&mut tr, b"row", n);
            let t = point(&mut tr, b"time", n);
            let a = eq_table(&x);
            let b = eq_table(&t);
            let mut prev = F::ZERO;
            let mut shift = F::ZERO;
            let mut lt = F::ZERO;
            let mut prefix = F::ZERO;
            let mut panels = F::ZERO;
            for (i, (&u, &v)) in a.iter().zip(&b).enumerate() {
                panels = panels.add(u.mul(v));
                assert_eq!(crate::b4_folded::eq_dot(&x, &t, i + 1), panels);
                shift = shift.add(prev.mul(v));
                lt = lt.add(prefix.mul(v));
                assert_eq!(lt_prefix_e4(i, &x), prefix);
                prev = u;
                prefix = prefix.add(u);
            }
            assert_eq!(shift, shifted(&x, &t));
            assert_eq!(lt, less(&x, &t));
            assert_eq!(prefix, lt_prefix_e4(a.len(), &x));
        }
    }
}
