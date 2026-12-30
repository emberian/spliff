//! Two independently masked commitments under the same PM60 map.
//! For x = (x0, x1), the sumcheck opens the constant coefficient of
//! D = L0 x0 + L1 x1. Absorb D and both cross terms before sampling c.
//! (L1 + c L0)(x0 + c x1) = L1 x0 + c D + c² L0 x1.
//! The folded image is T0 + c T1, derived here, never read from the proof.
use crate::sumcheck::{Rows, Targets};
use alloc::vec::Vec;
use spliff_core::wire::{TieRings, TIES};
use spliff_core::{codec::expand_root, field::*, SpliffProof, Transcript};

pub const EXTRA: usize = PM60_RANK + 2 * TIES;
pub const SINGLE: usize = 8192;
pub const MULTI: usize = 13312;

pub const fn coordinate_limit(tables: usize) -> usize {
    if tables == 1 {
        SINGLE
    } else {
        MULTI
    }
}

pub fn add_product(a: &Ring60, c: &Ring60, b: &Ring60) -> Ring60 {
    let v = inner60(core::slice::from_ref(c), core::slice::from_ref(b));
    core::array::from_fn(|i| add60(a[i], v[i]))
}

pub struct Fold {
    pub challenge: [i8; PM60_D],
    pub root: Vec<Ring60>,
    pub linear: Rows,
    pub tie: TieRings,
}

pub fn fold(p: &SpliffProof, tr: &mut Transcript, rows: Rows, rhs: Targets) -> Option<Fold> {
    let rank = p.profile.rank();
    if !matches!(p.columns, 2 | 4 | 6)
        || (p.columns == 2 && p.cascade_commitments.len() != rank + 2 * TIES)
        || (matches!(p.columns, 4 | 6) && p.cascade_commitments.len() < rank + 2 * TIES)
        || p.root_commitment.len() != rank
        || rows.iter().any(|v| v.is_empty() || v.len() % 2 != 0)
    {
        return None;
    }
    crate::terminal::check_constants(&p.linear_tie_rings, rhs)?;
    let (second, rest) = p.cascade_commitments.split_at(rank);
    let cross = &rest[..2 * TIES];
    tr.absorb_rings(b"diagonal", &p.linear_tie_rings);
    tr.absorb_rings(b"cross", cross);
    let challenge = Transcript::draw_quinary_unit(&tr.squeeze_digest(b"pm60/two-column/v2"));
    let c = slots60(&challenge.map(i64::from));
    let linear = rows.map(|row| {
        let (l0, l1) = row.split_at(row.len() / 2);
        l1.iter()
            .zip(l0)
            // Unused public mask and pad positions are zero, including
            // the second column's mask bank in the first linear form.
            .map(|(a, b)| {
                if *b == [0; PM60_D] {
                    *a
                } else {
                    add_product(a, &c, b)
                }
            })
            .collect()
    });
    let root = p
        .root_commitment
        .iter()
        .zip(second)
        .map(|(a, b)| add_product(&expand_root(a), &c, &expand_root(b)))
        .collect();
    let tie = core::array::from_fn(|i| {
        add_product(
            &cross[2 * i],
            &c,
            &add_product(&p.linear_tie_rings[i], &c, &cross[2 * i + 1]),
        )
    });
    Some(Fold {
        challenge,
        root,
        linear,
        tie,
    })
}
