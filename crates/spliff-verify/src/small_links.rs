//! Use the same E4 link protocol on a small direct PM60 witness.
//! Here the root already commits every row. Each partial can therefore
//! be transposed into that row directly, without sending the B4 matrix.
//!
//! The link transcript is the hiding one. Its pads are coordinates of the
//! committed vector, placed after the witness rows, so the root binds them
//! before the first link challenge. Everything the link verifier cannot
//! check on sent values is one linear equation in the witness and the
//! pads, and enters the masked matrix sumcheck as four rows.
use crate::{
    links::{
        fold::Layout,
        protocol::{self, Session},
    },
    pcs::E4Cursor,
    relation::{Form, System},
    sumcheck::{DIGITS, LIMBS},
};
use alloc::vec::Vec;
use spliff_core::{
    field::{sub60, PM60_D},
    Slot8, SrelBundle, TableFoldSummary, Transcript, E4 as F,
};

/// Coordinates of one pad: four limbs for each coefficient of an E4.
pub const PAD_COORDS: usize = 4 * LIMBS;

/// Matrix rows added by [`tie`].
pub fn tie_rows(s: &SrelBundle) -> usize {
    if protocol::non_linear(s) {
        4
    } else {
        0
    }
}

/// Pads the link transcript of this layout consumes. None when the
/// witness and its pads exceed the data columns of the terminal key.
pub fn pad_count(s: &SrelBundle, l: &Layout) -> Option<usize> {
    if !protocol::non_linear(s) {
        return Some(0);
    }
    let pads = protocol::pad_count(s, l)?;
    let coords = l.m.checked_add(pads.checked_mul(PAD_COORDS)?)?;
    (coords <= crate::TERMINAL_DATA_RINGS * PM60_D).then_some(pads)
}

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
    if s.has_uniform_columns() {
        return None;
    }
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

/// Run the hiding link transcript and append its pad coordinates and its
/// one remaining equation to the matrix.
pub fn tie(
    sys: &mut System,
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    sess: &mut Session<'_>,
) -> Option<()> {
    if l.k != 1 || l.m != sys.coords {
        return None;
    }
    tr.absorb_bytes(b"pm60/row-links/e4/v2", &[]);
    // Zero- and one-chunk ROMs have no read claims. ports() enforces
    // their one-hot wires and the relation supplies any linear uses.
    if !protocol::non_linear(s) {
        return Some(());
    }
    let op = protocol::links_hiding(s, l, tr, sess)?;
    let &[z] = op.z.as_slice() else { return None };
    // The ledger holds sum_k c_k pad_k = rhs. The sent partial is
    // z = <weights, W> + pad_z. One coin joins the two.
    let coin = tr.draw_e4(b"partial-tie");
    let mut pads = core::mem::take(&mut sess.ledger.pads);
    pads.resize(sess.pads(), F::ZERO);
    let own = pads.get_mut(op.z_pad)?;
    *own = own.add(coin);
    let base = sys.coords;
    sys.coords = base.checked_add(pads.len().checked_mul(PAD_COORDS)?)?;
    if sys.coords > crate::TERMINAL_DATA_RINGS * PM60_D {
        return None;
    }
    equal_e4(sys, sess.ledger.rhs.add(coin.mul(z)), |add| {
        op.visit(l, |i, w| add(i, coin.mul(w)));
        for (k, c) in pads.iter().enumerate() {
            for i in 0..4 {
                let mut unit = F::ZERO;
                unit.0[i] = 1;
                let weight = c.mul(unit);
                for (limb, d) in DIGITS.into_iter().enumerate() {
                    add(base + k * PAD_COORDS + i * LIMBS + limb, weight.scale(d));
                }
            }
        }
    });
    Some(())
}

/// Verify and consume the link prefix, leaving the direct matrix rounds.
pub fn verify(
    sys: &mut System,
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    rounds: &mut Vec<(Slot8, Slot8)>,
) -> Option<()> {
    let mut io = E4Cursor::new(rounds);
    tie(sys, s, l, tr, &mut Session::verify(&mut io))?;
    let pairs = io.finish_prefix()?;
    rounds.drain(..pairs);
    Some(())
}
