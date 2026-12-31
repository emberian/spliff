//! Direct rank-one matrix compiler for small PM60 openings.
use crate::links::fold::Layout;
use alloc::vec::Vec;
use spliff_core::{field::*, srel::RowKind, SrelBundle, TableFoldSummary};

pub const MAX_DATA: usize = 4096;

/// A linear form. Constants and single-wire terms need no heap allocation.
#[derive(Clone, Default)]
pub struct Form {
    pub constant: u64,
    first: Option<(usize, u64)>,
    rest: Vec<(usize, u64)>,
}

impl Form {
    /// Sparse coefficients in compiler order, including repeated indices.
    pub fn terms(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        self.first.into_iter().chain(self.rest.iter().copied())
    }

    #[inline]
    pub fn var(i: usize) -> Self {
        Self {
            constant: 0,
            first: Some((i, 1)),
            rest: Vec::new(),
        }
    }
    #[inline]
    pub fn constant(c: u64) -> Self {
        Self {
            constant: c,
            first: None,
            rest: Vec::new(),
        }
    }
    #[inline]
    pub fn one() -> Self {
        Self::constant(1)
    }
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.constant == 0 && self.first.is_none()
    }
    #[inline]
    pub fn push_raw(&mut self, i: usize, k: u64) {
        if self.first.is_none() {
            self.first = Some((i, k));
        } else {
            self.rest.push((i, k));
        }
    }
    #[inline]
    pub fn term(&mut self, i: usize, k: i64) {
        self.push_raw(i, k.rem_euclid(P60 as i64) as u64);
    }
    pub fn eval(&self, x: &[i64]) -> u64 {
        let mut v = self.constant;
        if let Some((i, k)) = self.first {
            v = add60(v, mul60(k, signed60(x[i].into())));
            for &(j, kj) in &self.rest {
                v = add60(v, mul60(kj, signed60(x[j].into())));
            }
        }
        v
    }
    #[inline]
    pub fn transpose(&self, coeff: &mut [u64], constant: &mut u64, weight: u64) {
        self.try_transpose(coeff, constant, weight)
            .expect("form wire exceeds coefficient width");
    }

    #[inline]
    pub(crate) fn try_transpose(
        &self,
        coeff: &mut [u64],
        constant: &mut u64,
        weight: u64,
    ) -> Option<()> {
        if self.constant != 0 {
            *constant = add60(*constant, mul60(weight, self.constant));
        }
        let mut add = |(i, k): (usize, u64)| {
            let x = coeff.get_mut(i)?;
            *x = add60(*x, if k == 1 { weight } else { mul60(weight, k) });
            Some(())
        };
        if let Some(term) = self.first {
            add(term)?;
            for &term in &self.rest {
                add(term)?;
            }
        }
        Some(())
    }
}

pub struct Equation(pub Form, pub Form, pub Form);

#[derive(Default)]
pub struct System {
    pub packed: bool,
    pub equations: Vec<Equation>,
    pub coords: usize,
}
impl System {
    pub fn zero(&mut self, f: Form) {
        self.equations
            .push(Equation(f, Form::one(), Form::default()));
    }
    pub fn equal(&mut self, a: Form, b: Form) {
        self.equations.push(Equation(a, Form::one(), b));
    }
    pub fn bit(&mut self, i: usize) {
        let mut v = Form::var(i);
        v.constant = P60 - 1;
        self.equations
            .push(Equation(v, Form::var(i), Form::default()));
    }
}

/// Check the framing of a statement against the row counts of a receipt.
///
/// The statement starts with the public wires as dense bits and ends with
/// one of
/// - a `SPLIFF-APP\x01` trailer: relation name, opaque payload and the
///   active row count of every table as its last `8 * tables` bytes;
/// - a 64-byte `SPLIFF-PREFIX\x01` digest of a linked split chain, after
///   exactly 512 public bits;
/// - nothing, for a single unlinked table with one row;
/// - opaque bytes, for a single unlinked table without public wires.
///
/// A trailer reads its counts from the end of the statement, and without
/// one a table with public wires has one row, so no statement is accepted
/// with two different count vectors unless it is the opaque form. A relation
/// with several tables, links, a ROM or a memory always needs a trailer. The
/// opaque form does not bind the count: its callers read it from
/// [`VerifierKey::verify_and_counts`](crate::VerifierKey::verify_and_counts).
///
/// Unused bits of the last public byte are zero. The one exception is a
/// single public bit without a trailer, whose byte carries seven bits of
/// context that only the statement digest binds.
pub fn check_app_statement(
    s: &SrelBundle,
    active_rows: &[usize],
    public_bits: usize,
    stmt: &[u8],
) -> Option<()> {
    // Check key-side extents even for trailerless and cached statements.
    s.check_row_counts(active_rows)?;
    let expected = s.tables.iter().zip(active_rows).try_fold(0usize, |sum, (t, &n)| {
        sum.checked_add(n.checked_mul(t.public_ties as usize)?)
    })?;
    if public_bits != expected {
        return None;
    }
    let pub_bytes = public_bits.div_ceil(8);
    let tail = stmt.get(pub_bytes..)?;
    let padded = public_bits % 8 != 0 && (stmt[pub_bytes - 1] >> (public_bits % 8)) != 0;
    if let Some(prefix) = tail.strip_prefix(b"SPLIFF-PREFIX\x01") {
        return (!padded && prefix.len() == 64 && public_bits == 512 && s.has_link_protocol())
            .then_some(());
    }
    let Some(app) = tail.strip_prefix(b"SPLIFF-APP\x01") else {
        // Row counts are part of what a linked relation states.
        if s.tables.len() != 1
            || s.has_link_protocol()
            || !s.shout_roms.is_empty()
            || !s.twist_memories.is_empty()
        {
            return None;
        }
        if s.tables[0].public_ties == 0 {
            return (!tail.starts_with(b"SPLIFF-APP")).then_some(());
        }
        return (tail.is_empty() && active_rows == [1] && (!padded || public_bits == 1))
            .then_some(());
    };
    if padded || (public_bits == 0 && s.tables.iter().any(|t| t.public_ties > 0)) {
        return None;
    }
    let name = s.name.as_bytes();
    if u32::from_le_bytes(app.get(..4)?.try_into().ok()?) as usize != name.len() {
        return None;
    }
    let app = app[4..].strip_prefix(name)?;
    let len = usize::try_from(u64::from_le_bytes(app.get(..8)?.try_into().ok()?)).ok()?;
    let counts = app.get(8..)?.get(len..)?;
    if counts.len() != active_rows.len().checked_mul(8)?
        || counts
            .chunks_exact(8)
            .zip(active_rows)
            .any(|(b, &x)| b != (x as u64).to_le_bytes())
    {
        return None;
    }
    Some(())
}

pub fn compile(s: &SrelBundle, tables: &[TableFoldSummary], statement: &[u8]) -> Option<System> {
    compile_mode(s, tables, statement, false)
}

pub fn compile_mode(
    s: &SrelBundle,
    tables: &[TableFoldSummary],
    statement: &[u8],
    packed: bool,
) -> Option<System> {
    Some(compile_inner(s, tables, statement, packed)?.0)
}

/// Retain the checked layout for the link transcript on the same committed rows.
pub fn compile_packed(
    s: &SrelBundle,
    tables: &[TableFoldSummary],
    statement: &[u8],
) -> Option<(System, Option<Layout>)> {
    compile_inner(s, tables, statement, true)
}

fn compile_inner(
    s: &SrelBundle,
    tables: &[TableFoldSummary],
    statement: &[u8],
    packed: bool,
) -> Option<(System, Option<Layout>)> {
    if s.tables.is_empty() || s.tables.len() != tables.len() || s.has_uniform_columns() {
        return None;
    }
    let links = if crate::links::required(s) {
        if !packed {
            return None;
        }
        Some(crate::small_links::layout(s, tables, statement)?)
    } else {
        None
    };
    let mut sys = System {
        packed,
        ..Default::default()
    };
    let limit = if packed {
        crate::hop::coordinate_limit(tables.len())
    } else {
        MAX_DATA
    };
    let mut public = 0usize;
    let mut active_rows = Vec::new();
    for (idx, (spec, t)) in s.tables.iter().zip(tables).enumerate() {
        let width = spec.num_wires as usize;
        let n = usize::try_from(t.active_rows).ok()?;
        let pt = spec.public_ties as usize;
        if t.table_idx as usize != idx || n == 0 || width < 2 || pt > width - 2 {
            return None;
        }
        if links.is_none() {
            active_rows.push(n);
        }
        let off = sys.coords;
        sys.coords = off.checked_add(width.checked_mul(n)?)?;
        if sys.coords > limit {
            return None;
        }
        let per_row = width.checked_add(pt)?.checked_add(spec.constraints.len())?;
        sys.equations.try_reserve(n.checked_mul(per_row)?).ok()?;
        for row in 0..n {
            let base = off + width * row;
            sys.zero(Form::var(base));
            sys.equal(Form::var(base + 1), Form::one());
            for w in 2..width {
                sys.bit(base + w);
            }
            // Public inputs use dense little-endian row bits, table by table.
            for w in 0..pt {
                let bit = (*statement.get(public / 8)? >> (public % 8)) & 1;
                sys.equal(Form::var(base + 2 + w), Form::constant(bit as u64));
                public += 1;
            }
            if let Some(l) = &links {
                crate::small_links::ports(&mut sys, l, idx, base);
            }
            for r in &spec.constraints {
                compile_gate(&mut sys.equations, r, width, base)?;
            }
        }
    }
    // Layout::new has already checked the trailer on the linked path.
    if links.is_none() {
        check_app_statement(s, &active_rows, public, statement)?;
    }
    Some((sys, links))
}

fn compile_gate(
    gates: &mut Vec<Equation>,
    r: &spliff_core::srel::SparseRow,
    width: usize,
    base: usize,
) -> Option<()> {
    if !r.weighted_headroom_ok(1) {
        return None;
    }
    let var = |w: u32| ((w as usize) < width).then(|| base + w as usize);
    let mut f = Form::default();
    for (i, k) in r.coefficients() {
        f.term(var(i)?, k);
    }
    let equation = match r.kind() {
        RowKind::BilinearProduct => {
            let gate = r.bilinear()?;
            let mut factor = |terms: &[(u32, i8)]| {
                let mut x = Form::default();
                for &(i, k) in terms {
                    x.term(var(i)?, i64::from(k));
                }
                // Equality alone allows non-Boolean factors, e.g. 2 * 0.
                if !spliff_core::srel::BilinearProduct::is_literal(terms) {
                    gates.push(Equation(x.clone(), x.clone(), x.clone()));
                }
                Some(x)
            };
            Equation(factor(gate.lhs)?, factor(gate.rhs)?, f)
        }
        RowKind::Product(a, b) => Equation(Form::var(var(a)?), Form::var(var(b)?), f),
        RowKind::AffineBit => Equation(f.clone(), f.clone(), f),
        RowKind::Linear | RowKind::Weighted => Equation(f, Form::one(), Form::default()),
    };
    gates.push(equation);
    Some(())
}

/// Relation owned by a verifier key. As with the terminal matrix, a
/// mutable borrow drops the derived data before exposing the source.
/// A different relation identity still needs a new verifier key.
pub struct RelationKey {
    bundle: SrelBundle,
    pub(crate) folded_tables: crate::LazyKey<Vec<crate::folded::columns::FoldedTablePlan>>,
    prepared: crate::LazyKey<Option<PreparedRelation>>,
    pub(crate) folded_schedule: crate::LazyKey<crate::folded::Schedule>,
}

impl From<SrelBundle> for RelationKey {
    fn from(bundle: SrelBundle) -> Self {
        Self {
            bundle,
            folded_tables: crate::LazyKey::new(),
            prepared: crate::LazyKey::new(),
            folded_schedule: crate::LazyKey::new(),
        }
    }
}

impl core::ops::Deref for RelationKey {
    type Target = SrelBundle;
    fn deref(&self) -> &SrelBundle {
        &self.bundle
    }
}

impl core::ops::DerefMut for RelationKey {
    fn deref_mut(&mut self) -> &mut SrelBundle {
        self.prepared.take();
        self.folded_tables.take();
        self.folded_schedule.take();
        &mut self.bundle
    }
}

/// One copy of each unlinked table's gates, with row-local wire indices.
/// Neither statement bits nor proof-supplied row counts enter this cache.
struct PreparedRelation(Vec<Template>);

struct Template {
    width: usize,
    public: usize,
    gates: Vec<Equation>,
}

pub(crate) enum Row<'a> {
    Gate(usize, &'a Equation),
    Bit(usize),
    Equal(usize, bool),
}

impl PreparedRelation {
    fn new(s: &SrelBundle) -> Option<Self> {
        let mut templates = Vec::with_capacity(s.tables.len());
        for t in &s.tables {
            let width = t.num_wires as usize;
            let public = t.public_ties as usize;
            if width < 2 || public > width - 2 {
                return None;
            }
            let mut gates = Vec::with_capacity(t.constraints.len());
            for r in &t.constraints {
                compile_gate(&mut gates, r, width, 0)?;
            }
            templates.push(Template {
                width,
                public,
                gates,
            });
        }
        Some(Self(templates))
    }
}

impl RelationKey {
    pub(crate) fn bind<'a>(
        &'a self,
        tables: &[TableFoldSummary],
        statement: &'a [u8],
    ) -> Option<(usize, usize, impl Iterator<Item = Row<'a>> + 'a)> {
        if tables.is_empty()
            || self.tables.len() != tables.len()
            || self.bundle.has_uniform_columns()
        {
            return None;
        }
        let plan = self
            .prepared
            .get_or_init(|| PreparedRelation::new(&self.bundle))
            .as_ref()?;
        let limit = crate::hop::coordinate_limit(tables.len());
        let mut active = Vec::with_capacity(tables.len());
        let (mut coords, mut public, mut count) = (0usize, 0usize, 0usize);
        for (i, (plan, t)) in plan.0.iter().zip(tables).enumerate() {
            let n = usize::try_from(t.active_rows).ok()?;
            let width = plan.width;
            let pt = plan.public;
            if t.table_idx as usize != i || n == 0 {
                return None;
            }
            coords = coords.checked_add(width.checked_mul(n)?)?;
            if coords > limit {
                return None;
            }
            let per_row = width.checked_add(pt)?.checked_add(plan.gates.len())?;
            count = count.checked_add(per_row.checked_mul(n)?)?;
            public += pt * n;
            active.push(n);
        }
        check_app_statement(&self.bundle, &active, public, statement)?;
        let (mut offset, mut bit) = (0, 0);
        let rows = plan.0.iter().zip(active).flat_map(move |(plan, n)| {
            let (start, first) = (offset, bit);
            let width = plan.width;
            let pt = plan.public;
            offset += n * width;
            bit += n * pt;
            (0..n).flat_map(move |r| {
                let base = start + r * width;
                [Row::Equal(base, false), Row::Equal(base + 1, true)]
                    .into_iter()
                    .chain((2..width).map(move |w| Row::Bit(base + w)))
                    .chain((0..pt).map(move |w| {
                        let b = first + r * pt + w;
                        Row::Equal(base + 2 + w, (statement[b / 8] >> (b % 8)) & 1 != 0)
                    }))
                    .chain(plan.gates.iter().map(move |g| Row::Gate(base, g)))
            })
        });
        Some((coords, count, rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use spliff_core::{HotwireLinkSpec, TableSpec};

    fn dummy_bundle(name: &str, linked: bool) -> SrelBundle {
        SrelBundle {
            name: String::from(name),
            tables: alloc::vec![TableSpec {
                name: String::from("t"),
                num_wires: 1026,
                public_ties: 1024,
                num_hints: 0,
                onehot_chunks: Vec::new(),
                constraints: Vec::new(),
                forward_schedule: Vec::new(),
            }],
            shout_roms: Vec::new(),
            twist_memories: Vec::new(),
            hotwire: linked.then(|| HotwireLinkSpec {
                regions: alloc::vec![(0, Vec::new(), Vec::new(), Vec::new())],
                virtual_reads: Vec::new(),
                bindings: Vec::new(),
            }),
        }
    }

    #[test]
    fn mutable_relation_discards_cached_folded_schedule() {
        let mut s = RelationKey::from(dummy_bundle("cache", false));
        let plan =
            crate::folded::Schedule::new::<true>(&s, alloc::vec![1], &[0; 128], false, false, 0)
                .unwrap();
        assert!(s.folded_schedule.set(plan).is_ok());
        assert!(s.folded_tables.set(Vec::new()).is_ok());
        assert!(s.folded_schedule.get().is_some());
        s.tables[0].num_wires += 1;
        assert!(s.folded_schedule.get().is_none());
        assert!(s.folded_tables.get().is_none());
    }

    #[test]
    fn check_app_statement_rejects_prefix_truncation_and_bad_tails() {
        let mut s = dummy_bundle("shielded-transfer", false);
        let name = s.name.as_bytes();
        // 2-row statement: row0 (128 B) || row1 (128 B) || SPLIFF-APP\x01 || name || data || 2u64
        let mut stmt2 = alloc::vec![0x11u8; 128];
        let mut row1 = alloc::vec![0x22u8; 128];
        // Even if attacker embeds a synthetic SPLIFF-APP\x01 inside row1, the true final count is 2!
        let mut fake = b"SPLIFF-APP\x01".to_vec();
        fake.extend((name.len() as u32).to_le_bytes());
        fake.extend(name);
        // Set fake data_len so counts lands at the end of stmt2 (which holds 2u64, not 1u64).
        let real_trailer_len = 11 + 4 + name.len() + 8 + 8;
        let fake_data_len = (128 - fake.len() - 8) + real_trailer_len - 8;
        fake.extend((fake_data_len as u64).to_le_bytes());
        row1[..fake.len()].copy_from_slice(&fake);
        stmt2.extend(&row1);
        stmt2.extend(b"SPLIFF-APP\x01");
        stmt2.extend((name.len() as u32).to_le_bytes());
        stmt2.extend(name);
        stmt2.extend(0u64.to_le_bytes());
        stmt2.extend(2u64.to_le_bytes());

        // Honest 2-row count passes.
        assert!(check_app_statement(&s, &[2], 2048, &stmt2).is_some());
        // Prefix-truncation forgery claiming 1 row MUST fail (both with normal row1 and fake header!).
        assert!(check_app_statement(&s, &[1], 1024, &stmt2).is_none());
        let mut stmt2_plain = alloc::vec![0x11u8; 256];
        stmt2_plain.extend(b"SPLIFF-APP\x01");
        stmt2_plain.extend((name.len() as u32).to_le_bytes());
        stmt2_plain.extend(name);
        stmt2_plain.extend(0u64.to_le_bytes());
        stmt2_plain.extend(2u64.to_le_bytes());
        assert!(check_app_statement(&s, &[1], 1024, &stmt2_plain).is_none());

        assert!(check_app_statement(&s, &[1], 1, &[1]).is_none());
        assert!(check_app_statement(&s, &[usize::MAX], 0, &[]).is_none());

        s.tables[0].public_ties = 10;
        // Multi-byte raw public bits: exact length passes, trailing garbage or high bits fail.
        assert!(check_app_statement(&s, &[1], 10, &[0xff, 0x03]).is_some());
        assert!(check_app_statement(&s, &[1], 10, &[0xff, 0x07]).is_none());
        s.tables[0].public_ties = 8;
        assert!(check_app_statement(&s, &[1], 8, &[0xff, 0x00]).is_none());
        s.tables[0].public_ties = 1;
        assert!(check_app_statement(&s, &[1], 1, &[0xff]).is_some());
        // Single-byte trailered statement still rejects non-zero unused high bits.
        let mut bad_hi_app = alloc::vec![0x03u8];
        bad_hi_app.extend(b"SPLIFF-APP\x01");
        bad_hi_app.extend((name.len() as u32).to_le_bytes());
        bad_hi_app.extend(name);
        bad_hi_app.extend(0u64.to_le_bytes());
        bad_hi_app.extend(1u64.to_le_bytes());
        assert!(check_app_statement(&s, &[1], 1, &bad_hi_app).is_none());
        bad_hi_app[0] = 0x01;
        assert!(check_app_statement(&s, &[1], 1, &bad_hi_app).is_some());

        // Valid SPLIFF-PREFIX\x01 (64B) on 512-bit linked split circuit passes; wrong length/unlinked fails.
        let mut linked = dummy_bundle("split", true);
        linked.tables[0].public_ties = 512;
        s.tables[0].public_ties = 512;
        let mut split_stmt = alloc::vec![0xaa; 64];
        split_stmt.extend(b"SPLIFF-PREFIX\x01");
        split_stmt.extend([0x55u8; 64]);
        assert!(check_app_statement(&linked, &[1], 512, &split_stmt).is_some());
        assert!(check_app_statement(&s, &[1], 512, &split_stmt).is_none());
        split_stmt.push(0);
        assert!(check_app_statement(&linked, &[1], 512, &split_stmt).is_none());

        // Zero-public-wire tables accept opaque non-SPLIFF-APP labels, while still enforcing
        // SPLIFF-APP\x01 counts at byte 0 and rejecting malformed SPLIFF-APP headers.
        let mut no_pub = dummy_bundle("opaque", false);
        no_pub.tables[0].public_ties = 0;
        assert!(check_app_statement(&no_pub, &[5], 0, b"public").is_some());
        assert!(check_app_statement(&no_pub, &[5], 0, b"SPLIFF-APP\x02bad").is_none());
        let mut app0 = b"SPLIFF-APP\x01".to_vec();
        app0.extend((6u32).to_le_bytes());
        app0.extend(b"opaque");
        app0.extend(0u64.to_le_bytes());
        app0.extend(5u64.to_le_bytes());
        assert!(check_app_statement(&no_pub, &[5], 0, &app0).is_some());
        assert!(check_app_statement(&no_pub, &[], 0, &app0[..app0.len() - 8]).is_none());
        assert!(check_app_statement(&no_pub, &[4], 0, &app0).is_none());
    }

    fn trailer(name: &str, payload: usize, counts: &[u64]) -> Vec<u8> {
        let mut t = b"SPLIFF-APP\x01".to_vec();
        t.extend((name.len() as u32).to_le_bytes());
        t.extend(name.as_bytes());
        t.extend((payload as u64).to_le_bytes());
        t.resize(t.len() + payload, 0x5a);
        for n in counts {
            t.extend(n.to_le_bytes());
        }
        t
    }

    /// Every count from 0 to `max` that the framing check accepts.
    fn accepted(s: &SrelBundle, stmt: &[u8], max: usize) -> Vec<usize> {
        let pt = s.tables[0].public_ties as usize;
        (0..=max)
            .filter(|&n| check_app_statement(s, &[n], n * pt, stmt).is_some())
            .collect()
    }

    #[test]
    fn a_statement_has_one_row_count() {
        // Three public rows whose second row spells a one-row trailer.
        let s = dummy_bundle("shielded-transfer", false);
        let mut forged = alloc::vec![0x11u8; 128];
        let head = trailer(&s.name, 0, &[]);
        let fill = 256 - head.len() - 8;
        forged.extend(&trailer(&s.name, fill, &[1]));
        assert_eq!(forged.len(), 3 * 128);
        assert_eq!(accepted(&s, &forged, 4), [1]);
        // The same rows under their own trailer bind three.
        let mut honest = forged.clone();
        honest.extend(trailer(&s.name, 0, &[3]));
        assert_eq!(accepted(&s, &honest, 4), [3]);
        // Without a trailer only one row is a statement.
        assert_eq!(accepted(&s, &[0x11; 128], 4), [1]);
        assert_eq!(accepted(&s, &[0x11; 384], 4), []);

        // Four public bits per row: a zero second row is not optional.
        let mut nibble = dummy_bundle("nibble", false);
        nibble.tables[0].public_ties = 4;
        assert_eq!(accepted(&nibble, &[0x0a], 4), [1]);
        assert_eq!(accepted(&nibble, &[0x1a], 4), []);
        let mut two = alloc::vec![0x0a];
        two.extend(trailer("nibble", 0, &[2]));
        assert_eq!(accepted(&nibble, &two, 4), [2]);

        // One public bit: the other seven are context of a single row.
        let mut bit = dummy_bundle("bit", false);
        bit.tables[0].public_ties = 1;
        assert_eq!(accepted(&bit, &[0xff], 9), [1]);
        let mut eight = alloc::vec![0xff];
        eight.extend(trailer("bit", 0, &[8]));
        assert_eq!(accepted(&bit, &eight, 9), [8]);

        // Linked relations, ROMs, memories and several tables state their
        // counts. An opaque statement binds none of them.
        let mut linked = dummy_bundle("run", true);
        linked.tables[0].public_ties = 0;
        assert_eq!(accepted(&linked, b"run of 65536 cycles", 8), []);
        assert_eq!(accepted(&linked, b"", 8), []);
        assert_eq!(accepted(&linked, &trailer("run", 3, &[5]), 8), [5]);
        let mut memory = dummy_bundle("ram", false);
        memory.tables[0].public_ties = 0;
        memory.twist_memories.push(spliff_core::srel::TwistMemSpec {
            name: alloc::string::String::new(),
            log_cells: 0,
            block_words: 1,
            accessor_table: 0,
            addr_chunks: alloc::vec![],
            delta_wires: alloc::vec![],
        });
        assert_eq!(accepted(&memory, b"opaque", 8), []);
        assert_eq!(accepted(&memory, &trailer("ram", 0, &[3]), 8), [3]);
        let mut tables = dummy_bundle("pair", false);
        tables.tables[0].public_ties = 0;
        tables.tables.push(tables.tables[0].clone());
        assert!(check_app_statement(&tables, &[2, 3], 0, b"opaque").is_none());
        let both = trailer("pair", 0, &[2, 3]);
        assert!(check_app_statement(&tables, &[2, 3], 0, &both).is_some());
        assert!(check_app_statement(&tables, &[3, 2], 0, &both).is_none());

        // A single unlinked table without public wires keeps opaque
        // statements. Its count comes from the receipt, not the statement.
        let mut opaque = dummy_bundle("opaque", false);
        opaque.tables[0].public_ties = 0;
        assert_eq!(accepted(&opaque, b"label", 3), [0, 1, 2, 3]);
    }
}
