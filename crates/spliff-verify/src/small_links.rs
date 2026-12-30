//! Use the same Slot8 link protocol on a small direct PM60 witness.
//! Here the root already commits every row. Each partial can therefore
//! be transposed into that row directly, without sending the B4 matrix.
use crate::{
    links::{
        fold::Layout,
        protocol::{self, Channel, Query, Work},
    },
    relation::{Form, System},
};
use alloc::vec::Vec;
use spliff_core::{
    field::{signed60, sub60},
    Slot8 as F, SrelBundle, TableFoldSummary, Transcript,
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
    // partials to one Slot8, independent of the number of active rows.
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

// Each extension-field equality contributes eight ordinary matrix rows.
// The matrix sumcheck batches these with the rest of the relation.
fn equal_slot(sys: &mut System, expected: F, terms: impl FnOnce(&mut dyn FnMut(usize, F))) {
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
    tr.absorb_bytes(b"pm60/row-links/v2", &[]);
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
            tr.absorb_slot8(&y);
            equal_slot(sys, y, |add| {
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
    equal_slot(sys, z, |add| op.visit(l, add));
    Some(())
}

struct Reader<'a> {
    slots: &'a [(F, F)],
    pos: usize,
}
impl Channel for Reader<'_> {
    fn value(&mut self, _: Query<'_>) -> Option<F> {
        let p = self.slots.get(self.pos / 2)?;
        self.pos += 1;
        Some(if self.pos % 2 == 1 { p.0 } else { p.1 })
    }
    fn start(&mut self, _: Work<'_>) -> Option<()> {
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<F>> {
        (0..=d).map(|_| self.value(Query::At(0, 0))).collect()
    }
    fn bind(&mut self, _: F) {}
}

pub(crate) fn verify(
    sys: &mut System,
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    rounds: &mut Vec<(F, F)>,
) -> Option<()> {
    let mut io = Reader {
        slots: rounds,
        pos: 0,
    };
    tie(sys, s, l, tr, &mut io)?;
    if io.pos % 2 != 0 && io.value(Query::At(0, 0))? != F::ZERO {
        return None;
    }
    let pairs = io.pos / 2;
    rounds.drain(..pairs);
    Some(())
}
