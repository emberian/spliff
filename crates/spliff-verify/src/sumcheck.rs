//! Evaluation-form quadratic sumcheck. The second endpoint is implicit.
//! The committed blind bank also supplies the separable Libra polynomial.
use crate::relation::{Equation, Row, System};
use alloc::{vec, vec::Vec};
use spliff_core::{field::*, wire::TIES, SpliffProof, TerminalProfile, Transcript};

pub type Rows = [Vec<Ring60>; TIES];
pub type Targets = [u64; TIES];

pub fn challenge(tr: &mut Transcript, zero: Slot8, two: Slot8) -> Slot8 {
    tr.absorb_slot8(&zero);
    tr.absorb_slot8(&two);
    tr.draw_slot8(b"quadratic")
}

pub fn next(claim: Slot8, zero: Slot8, two: Slot8, x: Slot8) -> Slot8 {
    let one = claim.sub(zero);
    let second = two.sub(one).sub(one).add(zero).scale(P60.div_ceil(2));
    zero.add(x.mul(one.sub(zero).add(x.sub(Slot8::ONE).mul(second))))
}

pub(crate) fn dot(x: Slot8, y: Slot8) -> u64 {
    red128_p60(x.0.into_iter().zip(y.0).map(|(a, b)| wide_mul(a, b)).sum())
}

/// Four short limbs per field element. Reserve separate ring positions for
/// the diagonal masks so each of the two cross terms has its own mask too.
pub const LIMBS: usize = 4;
pub const DIGITS: [u64; LIMBS] = [1, 1 << 15, 1 << 30, 1 << 45];
pub const MASK_RINGS: usize = TIES * LIMBS;
pub const PAD_START: usize = MASK_RINGS * PM60_D;

/// Rings holding the tie masks: one 12-ring block per column for the
/// diagonal masks, and a second block per column for the cross terms.
pub const fn mask_rings(two: bool) -> usize {
    if two {
        2 * MASK_RINGS
    } else {
        MASK_RINGS
    }
}

/// Rings holding the Libra pads of a direct sumcheck. A sumcheck of `r`
/// rounds reads `2r + 2` pads of 32 coefficients, that is `r + 1` rings.
pub const fn pad_rings(rounds: usize, two: bool) -> usize {
    if rounds == 0 {
        0
    } else if two {
        (rounds + 1).div_ceil(2)
    } else {
        rounds + 1
    }
}

/// Mask and pad rings lead the bank. Their four-limb sums enter published
/// linear relations: each tie ring and each sumcheck message is one of
/// them plus a function of the witness.
pub const fn exposed_rings(rounds: usize, two: bool) -> usize {
    mask_rings(two) + pad_rings(rounds, two)
}

/// Bank rings per column, excluding the rank-sized error block.
///
/// `CompactZk` and `ZeroAbortZk`: the exposed rings, then
/// `secret_rings()` Gaussian rings that enter no published relation.
/// With the error block these are the Module-LWE secret of the root.
///
/// Statistical tags: the salt bank has `secret_rings()` rings (92 with
/// two columns) and the tie masks are its first rings. Their sums are
/// counted against the salt entropy as leakage of the tie rings. Pad
/// rings are added on top, since each pad ring publishes fewer bits than
/// it holds.
pub const fn bank_width(profile: TerminalProfile, rounds: usize, two: bool) -> usize {
    match profile {
        TerminalProfile::StatisticalLhlZk | TerminalProfile::StatisticalLhlZk72 => {
            // Two roots, one diagonal and two cross terms per tie. With only
            // 14 error rings credited per column, one slot supplies
            // 2 * (8 * (92 + 14) - 12) * 18 = 30,096 bits vs 61 * 480 + 264.
            (if two { 92 } else { profile.secret_rings() }) + pad_rings(rounds, two)
        }
        _ => exposed_rings(rounds, two) + profile.secret_rings(),
    }
}

/// u(1-2X) + v X(X-1) has zero Boolean sum for arbitrary u,v.
pub fn basis(x: Slot8) -> [Slot8; 2] {
    [Slot8::ONE.sub(x.add(x)), x.mul(x.sub(Slot8::ONE))]
}

fn cube_serial(point: &[Slot8]) -> Vec<Slot8> {
    let mut eq = vec![Slot8::ZERO; 1 << point.len()];
    if let Some(first) = eq.first_mut() {
        *first = Slot8::ONE;
    }
    for (i, &x) in point.iter().enumerate() {
        let len = 1 << i;
        let (left, right) = eq.split_at_mut(len);
        for (lo, hi) in left.iter_mut().zip(right) {
            *hi = lo.mul(x);
            *lo = lo.sub(*hi);
        }
    }
    eq
}

/// Multilinear equality weights in Boolean index order, low bit first.
pub fn cube(r: &[Slot8]) -> Vec<Slot8> {
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    if r.len() >= 10 && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        let mid = r.len() / 2;
        let lo = cube_serial(&r[..mid]);
        let hi = cube_serial(&r[mid..]);
        let lo_len = lo.len();
        let mut out = vec![Slot8::ZERO; 1 << r.len()];
        out.par_chunks_mut(lo_len)
            .zip(hi.par_iter())
            .for_each(|(chunk, &h)| {
                for (dst, &l) in chunk.iter_mut().zip(&lo) {
                    *dst = h.mul(l);
                }
            });
        return out;
    }
    cube_serial(r)
}

// dot(m, x*y) = dot(reverse(reverse(m)*x), y). Reversing the
// coefficients leaves the wrapped terms on the same side of X^8 = ZETA16.
fn transpose_product(mut m: Slot8, x: Slot8) -> Slot8 {
    m.0.reverse();
    let mut p = m.mul(x);
    p.0.reverse();
    p
}

/// Transpose the Libra evaluation into the *same* short opening as the
/// witness. The prover cannot choose a correction after the last challenge.
pub(crate) fn masked_row(
    mut data: Vec<u64>,
    point: &[Slot8],
    mix: Slot8,
    endpoints: [(Slot8, Slot8); 2],
    p: &SpliffProof,
    index: usize,
) -> Option<Vec<Ring60>> {
    let two = p.columns == 2 || p.columns == 4;
    let columns = 1 + usize::from(two);
    let width = data.len().div_ceil(columns * PM60_D) * PM60_D;
    data.resize(columns * width, 0);
    let bank_len = bank_width(p.profile, point.len(), two);
    let stride = width / PM60_D + bank_len;
    let mut row = Vec::with_capacity(stride * columns);
    for column in 0..columns {
        let offset = column * width;
        row.extend(crate::terminal::adjoint(&data[offset..offset + width]));
        let bank = row.len();
        row.resize(bank + bank_len, [0; PM60_D]);
        // Constants are unchanged by the adjoint and occupy coefficient
        // zero in each slot. Each diagonal and cross term has its own mask.
        let start = bank + column * MASK_RINGS + index * LIMBS;
        let masks = row.get_mut(start..start + LIMBS)?;
        for (ring, d) in masks.iter_mut().zip(DIGITS) {
            for a in ring.iter_mut().step_by(8) {
                *a = d;
            }
        }
    }
    // Pack only the occupied pad coefficients, in the same order as
    // the two banks. Do not transform the unused suffix of either bank.
    let start = columns * MASK_RINGS;
    let capacity = pad_rings(point.len(), two) * PM60_D;
    let mut pads = Vec::with_capacity((2 * point.len() + 2) * 8 * LIMBS);
    let mut add_pad = |weight: Slot8, mix: Slot8| {
        for k in transpose_product(mix, weight).0 {
            pads.extend(DIGITS.map(|d| mul60(k, d)));
        }
    };
    let mut scale = pow60(P60.div_ceil(2), point.len().saturating_sub(1) as u64);
    for &x in point {
        for w in basis(x) {
            add_pad(w.scale(scale), mix);
        }
        scale = add60(scale, scale);
    }
    for (w, m) in endpoints {
        add_pad(w, m);
    }
    if pads.len() > capacity * columns {
        return None;
    }
    for (column, part) in pads.chunks(capacity).enumerate() {
        let offset = column * stride + width / PM60_D + start;
        let rings = crate::terminal::adjoint(part);
        row[offset..offset + rings.len()].copy_from_slice(&rings);
    }
    Some(row)
}

// The unweighted right factor and gamma-weighted left and output
// factors share two small equality tables. The last two vertices are
// the masks, so we also return their unweighted equality coefficients.
fn project<'a>(
    (coords, count, mut rows): (usize, usize, impl Iterator<Item = Row<'a>>),
    point: &[Slot8],
    gamma: Slot8,
    mixes: [[Slot8; 3]; TIES],
) -> Option<([Vec<u64>; TIES], Targets, [Slot8; 2])> {
    // Split the equality tensor so a row i = h * stride + l has
    // e_i = top[h] * bottom[l]. Weight the two factors separately.
    let split = (point.len() / 2 + 1).min(point.len());
    let bottom = cube(&point[..split]);
    let top = cube(&point[split..]);
    let stride = bottom.len();
    let last = *top.last()?;
    let [.., a, b] = bottom.as_slice() else {
        return None;
    };
    let pads = [last.mul(*a), last.mul(*b)];
    let mut power = Slot8::ONE;
    let weighted: Vec<_> = bottom
        .iter()
        .map(|&e| {
            let v = e.mul(power);
            power = power.mul(gamma);
            v
        })
        .collect();

    let mut coeff: [Vec<u64>; TIES] = core::array::from_fn(|_| vec![0; coords]);
    let mut constants = [0; TIES];
    // power = gamma^stride. Transpose the high factor onto each
    // projection once per block instead of multiplying two Slot8s per row.
    let mut weight = Slot8::ONE;
    for &hi in top.iter().take((count + stride - 1) >> split) {
        let weighted_hi = hi.mul(weight);
        let projected = mixes.map(|[l, r, o]| {
            [
                transpose_product(l, weighted_hi),
                transpose_product(r, hi),
                transpose_product(o, weighted_hi),
            ]
        });
        for ((&w, &e), row) in weighted.iter().zip(&bottom).zip(&mut rows) {
            for j in 0..TIES {
                let mix = &projected[j];
                let l = dot(mix[0], w);
                let r = dot(mix[1], e);
                let c = &mut constants[j];
                match row {
                    #[cfg(not(target_family = "wasm"))]
                    Row::Bit(at) => {
                        // (x - 1) * x = 0
                        coeff[j][at] = add60(coeff[j][at], add60(l, r));
                        *c = sub60(*c, l);
                    }
                    #[cfg(not(target_family = "wasm"))]
                    Row::Equal(at, bit) => {
                        // x * 1 = bit
                        coeff[j][at] = add60(coeff[j][at], l);
                        *c = add60(*c, r);
                        if bit {
                            *c = add60(*c, dot(mix[2], w));
                        }
                    }
                    Row::Gate(base, Equation(a, b, o)) => {
                        let dst = coeff[j].get_mut(base..)?;
                        a.try_transpose(dst, c, l)?;
                        b.try_transpose(dst, c, r)?;
                        if !o.is_zero() {
                            o.try_transpose(dst, c, dot(mix[2], w))?;
                        }
                    }
                }
            }
        }
        weight = weight.mul(power);
    }
    Some((coeff, constants, pads))
}

/// Bind the three terminal evaluations before projecting the 24 base
/// field equations onto independent masked constant terms.
pub fn linear(sys: &System, tr: &mut Transcript, p: &SpliffProof) -> Option<(Rows, Targets)> {
    linear_rows(
        (
            sys.coords,
            sys.equations.len(),
            sys.equations.iter().map(|e| Row::Gate(0, e)),
        ),
        tr,
        p,
    )
}

pub(crate) fn linear_rows<'a>(
    rows: (usize, usize, impl Iterator<Item = Row<'a>>),
    tr: &mut Transcript,
    p: &SpliffProof,
) -> Option<(Rows, Targets)> {
    let n = rows.1.checked_add(2)?.checked_next_power_of_two()?;
    let (&(a, b), rounds) = p.sumcheck_rounds.split_last()?;
    if rounds.len() != n.ilog2() as usize {
        return None;
    }
    let gamma = tr.draw_slot8(b"rows");
    let mut claim = Slot8::ZERO;
    let mut point = Vec::with_capacity(rounds.len());
    for &(zero, two) in rounds {
        let x = challenge(tr, zero, two);
        claim = next(claim, zero, two, x);
        point.push(x);
    }
    let c = a.mul(b).sub(claim);
    tr.absorb_slot8(&a);
    tr.absorb_slot8(&b);
    let mixes: [[Slot8; 3]; TIES] =
        core::array::from_fn(|_| core::array::from_fn(|_| tr.draw_slot8(b"project")));
    let (coeff, constants, pads) = project(rows, &point, gamma, mixes)?;
    // c = O(r) - R(r). The last two rows are (padA,0,0), (0,padB,0).
    let mut rows = Rows::default();
    let mut targets = [0; TIES];
    for (j, data) in coeff.into_iter().enumerate() {
        let mix = mixes[j];
        let rhs = add60(dot(mix[0], a), add60(dot(mix[1], b), dot(mix[2], c)));
        targets[j] = sub60(rhs, constants[j]);
        let endpoints = [(pads[0], mix[0]), (pads[1], mix[1])];
        rows[j] = masked_row(data, &point, Slot8::ZERO.sub(mix[2]), endpoints, p, j)?;
    }
    Some((rows, targets))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::relation::Form;

    #[test]
    fn projections_match_full_cube() {
        let mut tr = Transcript::cascade();
        for len in [0usize, 1, 5, 14, 15, 31, 62, 63, 65, 264, 1022, 1023] {
            let mut sys = System {
                coords: 17,
                ..Default::default()
            };
            for i in 0..len {
                let mut f = Form::var(i % 17);
                f.constant = (i * i) as u64;
                f.term((i + 2) % 17, -7);
                if i % 3 == 0 {
                    sys.zero(f);
                } else {
                    sys.equations
                        .push(Equation(f, Form::var((i + 4) % 17), Form::one()));
                }
            }
            let n = (len + 2).next_power_of_two();
            let point: Vec<_> = (0..n.ilog2()).map(|_| tr.draw_slot8(b"x")).collect();
            let eq = cube(&point);
            let mixes = core::array::from_fn(|_| core::array::from_fn(|_| tr.draw_slot8(b"mix")));
            for gamma in [Slot8::ZERO, Slot8::ONE, tr.draw_slot8(b"gamma")] {
                let (coeff, constants, pads) = project(
                    (
                        sys.coords,
                        sys.equations.len(),
                        sys.equations.iter().map(|e| Row::Gate(0, e)),
                    ),
                    &point,
                    gamma,
                    mixes,
                )
                .unwrap();
                assert_eq!(pads, eq[n - 2..]);
                for j in 0..TIES {
                    let mut row = vec![0; sys.coords];
                    let mut c = 0;
                    let mut power = Slot8::ONE;
                    for (Equation(l, r, o), &e) in sys.equations.iter().zip(&eq) {
                        let ew = e.mul(power);
                        l.transpose(&mut row, &mut c, dot(mixes[j][0], ew));
                        r.transpose(&mut row, &mut c, dot(mixes[j][1], e));
                        o.transpose(&mut row, &mut c, dot(mixes[j][2], ew));
                        power = power.mul(gamma);
                    }
                    assert_eq!(coeff[j], row);
                    assert_eq!(constants[j], c);
                }
            }
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn prepared_projection_rebinds_rows_and_bits() {
        use crate::relation::{compile_mode, RelationKey};
        use spliff_core::{srel::SparseRow, SrelBundle, TableFoldSummary, TableSpec};
        let spec = TableSpec {
            name: "bits".into(),
            num_wires: 7,
            num_hints: 0,
            public_ties: 3,
            onehot_chunks: vec![],
            forward_schedule: vec![],
            constraints: vec![
                SparseRow::linear(vec![(2, 1), (3, -1)]),
                SparseRow::product(vec![(4, 1)], 2, 3),
                SparseRow::affine_bit(vec![(5, 1), (6, -1)]),
                SparseRow::weighted([(4, 1, 9), (6, -1, 7)]),
            ],
        };
        let s = SrelBundle {
            name: "test".into(),
            tables: vec![spec.clone(), spec],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        };
        let mut plan = RelationKey::from(s);
        let mut tables = [0, 1].map(|table_idx| TableFoldSummary {
            table_idx,
            active_rows: 2,
            num_panels: 1,
            pack_rows: 1,
            stage1_digest: [0; 32],
        });
        let with_trailer = |raw: &[u8], n1: u64| {
            let mut stmt = raw.to_vec();
            stmt.extend_from_slice(b"SPLIFF-APP\x01");
            stmt.extend_from_slice(&4u32.to_le_bytes());
            stmt.extend_from_slice(b"test");
            stmt.extend_from_slice(&0u64.to_le_bytes());
            stmt.extend_from_slice(&2u64.to_le_bytes());
            stmt.extend_from_slice(&n1.to_le_bytes());
            stmt
        };
        let mut tr = Transcript::cascade();
        for n in [1, 2, 3] {
            tables[1].active_rows = n;
            let public_bits = (2 + n as usize) * 3;
            let hi_mask = if public_bits % 8 == 0 {
                0xff
            } else {
                (1u8 << (public_bits % 8)) - 1
            };
            for raw in [[0, 0], [0xad, 0x52], [255, 255]] {
                let raw_bits = [raw[0], raw[1] & hi_mask];
                assert!(plan.bind(&tables, &raw_bits, true).is_none());
                let bits = with_trailer(&raw_bits, n);
                let sys = compile_mode(&plan, &tables, &bits, true).unwrap();
                let rows = plan.bind(&tables, &bits, true).unwrap();
                assert_eq!((rows.0, rows.1), (sys.coords, sys.equations.len()));
                let log = (rows.1 + 2).next_power_of_two().ilog2();
                let point: Vec<_> = (0..log).map(|_| tr.draw_slot8(b"point")).collect();
                let mix = core::array::from_fn(|_| core::array::from_fn(|_| tr.draw_slot8(b"mix")));
                let gamma = tr.draw_slot8(b"weight");
                assert_eq!(
                    project(rows, &point, gamma, mix),
                    project(
                        (
                            sys.coords,
                            sys.equations.len(),
                            sys.equations.iter().map(|e| Row::Gate(0, e))
                        ),
                        &point,
                        gamma,
                        mix
                    )
                );
            }
            if hi_mask != 0xff {
                let bad = with_trailer(&[0, !hi_mask], n);
                assert!(plan.bind(&tables, &bad, true).is_none());
            }
        }
        assert!(plan.bind(&tables, &[0], true).is_none());
        assert!(plan.bind(&tables, &[0, 0, 0], true).is_none());
        assert!(plan.bind(&tables, b"aaSPLIFF-APP\x01", true).is_none());
        let ok = with_trailer(&[0; 2], 3);
        tables[0].active_rows = u64::MAX;
        assert!(plan.bind(&tables, &ok, true).is_none());
        tables[0].active_rows = 2;
        tables[1].table_idx = 0;
        assert!(plan.bind(&tables, &ok, true).is_none());
        tables[1].table_idx = 1;
        // A mutable borrow must invalidate the row-local gates.
        plan.tables[1]
            .constraints
            .push(SparseRow::linear(vec![(7, 1)]));
        assert!(plan.bind(&tables, &ok, true).is_none());
        plan.tables[1].constraints.pop();
        assert!(plan.bind(&tables, &ok, true).is_some());
    }
}
