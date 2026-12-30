//! Use the same E4 link protocol on a small direct PM60 witness.
//! Here the root already commits every row. Each partial can therefore
//! be transposed into that row directly, without sending the B4 matrix.
use crate::{
    links::{
        fold::Layout,
        protocol::{self, Channel, Query},
    },
    pcs::E4Cursor,
    relation::{Form, System},
};
use alloc::vec::Vec;
use spliff_core::{
    field::{signed60, sub60},
    Slot8, SrelBundle, TableFoldSummary, Transcript, E4 as F,
};

/// A direct witness stores one coordinate per physical wire in each active row.
pub fn fits(s: &SrelBundle, n: &[usize]) -> bool {
    !n.is_empty()
        && n.len() == s.tables.len()
        && n.iter().all(|&x| x > 0)
        && n.iter()
            .zip(&s.tables)
            .try_fold(0usize, |sum, (&n, t)| {
                sum.checked_add(n.checked_mul(t.num_wires as usize)?)
            })
            .is_some_and(|size| size <= crate::hop::coordinate_limit(n.len()))
}

pub fn layout(s: &SrelBundle, tables: &[TableFoldSummary], stmt: &[u8]) -> Option<Layout> {
    let n = tables
        .iter()
        .map(|t| usize::try_from(t.active_rows).ok())
        .collect::<Option<Vec<_>>>()?;
    if !fits(s, &n) {
        return None;
    }
    let mut l = Layout::new(s, n, stmt)?;
    // PM60 has committed W in full, so use a single vertical column.
    // All row variables are high variables. This reduces the final
    // partials to one E4 value, independent of the number of active rows.
    l.k = 1;
    l.m = 0;
    for (i, t) in s.tables.iter().enumerate() {
        l.offsets[i] = l.m;
        l.m += l.n[i] * t.num_wires as usize;
    }
    Some(l)
}

/// Equality of every chunk sum to one is checked on actual Boolean rows.
/// The offset window forbids an address carrying outside its low digit.
pub(crate) fn ports(sys: &mut System, l: &Layout, t: usize, base: usize) {
    for c in &l.chunks[t] {
        let mut sum = Form::default();
        for i in 0..1usize << c.log_width {
            sum.term(base + c.base_wire as usize + i, 1);
        }
        sys.equal(sum, Form::one());
    }
    for &(_, c, limit) in l.windows.iter().filter(|w| w.0 == t) {
        let mut sum = Form::default();
        for i in limit..1usize << c.log_width {
            sum.term(base + c.base_wire as usize + i, 1);
        }
        sys.zero(sum);
    }
}

// Each extension-field equality contributes four ordinary matrix rows.
// The matrix sumcheck batches these with the rest of the relation.
fn equal_e4(sys: &mut System, expected: F, terms: impl FnOnce(&mut dyn FnMut(usize, F))) {
    let mut rows = expected.0.map(|v| Form::constant(sub60(0, v)));
    terms(&mut |at, weight| {
        for (row, k) in rows.iter_mut().zip(weight.0) {
            if k != 0 {
                row.push_raw(at, k);
            }
        }
    });
    for row in rows {
        sys.zero(row);
    }
}

pub fn tie(
    sys: &mut System,
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    io: &mut dyn Channel,
) -> Option<()> {
    if l.k != 1 || l.m != sys.coords {
        return None;
    }
    tr.absorb_bytes(b"pm60/row-links/e4/v1", &[]);
    // One digit needs no sumcheck. Evaluate each virtual output at a
    // fresh row point and transpose the public ROM directly into W.
    for (id, rom) in s
        .shout_roms
        .iter()
        .enumerate()
        .filter(|(_, r)| r.addr_chunks.len() < 2)
    {
        let t = usize::from(rom.reader_table);
        let pt = protocol::point(tr, b"linear-rom", protocol::row_log(l, t));
        let eq = protocol::eq_table(&pt);
        let start = l.offsets[t];
        let width = s.tables[t].num_wires as usize;
        let base = start + rom.addr_chunks.first().map_or(1, |c| c.base_wire as usize);
        for (j, col) in rom.value_cols.iter().enumerate() {
            let y = io.value(Query::Rom(id, j, &pt))?;
            tr.absorb_e4(&y);
            equal_e4(sys, y, |add| {
                for (a, &e) in eq.iter().take(l.n[t]).enumerate() {
                    for (i, &v) in col.iter().enumerate() {
                        add(base + a * width + i, e.scale(signed60(v.into())));
                    }
                }
            });
        }
    }
    if !protocol::non_linear(s) {
        return Some(());
    }
    let op = protocol::links(s, l, tr, io)?;
    let &[z] = op.z.as_slice() else { return None };
    equal_e4(sys, z, |add| op.visit(l, add));
    Some(())
}

pub(crate) fn verify(
    sys: &mut System,
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    rounds: &mut Vec<(Slot8, Slot8)>,
) -> Option<()> {
    let mut io = E4Cursor::new(rounds);
    tie(sys, s, l, tr, &mut io)?;
    let pairs = io.finish_prefix()?;
    rounds.drain(..pairs);
    Some(())
}
