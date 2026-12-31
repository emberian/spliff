//! Shared-column prover for the linked explicit-response fold. `prove`,
//! `prove_with_engine` and `stage1` are a public-witness protocol: they
//! disclose unmasked linear combinations. `direct` runs the same link
//! schedule for a direct PM60 receipt under committed pads and discloses
//! none.
use crate::{stage1::GlobalFold, FusedTableEngine, ProveError, TableInputStream};
use rayon::prelude::*;
use spliff_core::{
    field::signed60, OneHotChunkSpec as Chunk, PrivacyMode, Slot8, SrelBundle, Transcript, E4 as F,
};
use spliff_verify::links::{
    fold::Layout,
    protocol::{self, eq_table, Channel, Query, Work},
};
mod fold;
pub(crate) mod grid;
pub(crate) mod partials;
mod poly;
mod trace;
pub(crate) mod twist;
use poly::Product;
use twist::Twist;

#[cfg(test)]
pub(crate) fn test_layout(s: &SrelBundle, rows: &[usize], public: &[u8]) -> Layout {
    let mut stmt = public.to_vec();
    stmt.extend_from_slice(b"SPLIFF-APP\x01");
    stmt.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
    stmt.extend_from_slice(s.name.as_bytes());
    stmt.extend_from_slice(&0u64.to_le_bytes());
    for &n in rows {
        stmt.extend_from_slice(&(n as u64).to_le_bytes());
    }
    Layout::new(s, rows.to_vec(), &stmt).unwrap()
}

#[inline]
fn bit(col: &[u64], index: usize) -> u8 {
    ((col[index / 64] >> (index % 64)) & 1) as u8
}

/// Read 1..=64 little-endian bits, including unaligned table boundaries.
#[inline]
pub(crate) fn word_slice(col: &[u64], index: usize, bits: usize) -> u64 {
    debug_assert!((1..=64).contains(&bits));
    let (i, shift) = (index / 64, index % 64);
    let mut word = col[i] >> shift;
    if shift + bits > 64 {
        word |= col[i + 1] << (64 - shift);
    }
    word & (u64::MAX >> (64 - bits))
}

/// Each physical row is written once into a zero-initialized column.
/// Keep both neighbours intact when rows share the same word.
#[cfg(test)]
fn write_row(col: &mut [u64], mut start: usize, mut bits: &[bool]) {
    while !bits.is_empty() {
        let shift = start % 64;
        let n = bits.len().min(64 - shift);
        let word = bits[..n]
            .iter()
            .rev()
            .fold(0u64, |x, &b| 2 * x + u64::from(b));
        col[start / 64] |= word << shift;
        bits = &bits[n..];
        start += n;
    }
}

/// Tensor eq(x,u) eq(y,u) directly. Each coordinate contributes a
/// low and a high multiplier, so no second dense table is needed.
pub(crate) fn paired_eq(x: &[F], y: &[F]) -> Vec<F> {
    debug_assert_eq!(x.len(), y.len());
    let mut out = vec![F::ZERO; 1 << x.len()];
    out[0] = F::ONE;
    for (j, (&a, &b)) in x.iter().zip(y).enumerate() {
        let lo = F::ONE.sub(a).mul(F::ONE.sub(b));
        let hi = a.mul(b);
        let (left, right) = out.split_at_mut(1 << j);
        for (v, w) in left.iter_mut().zip(right) {
            *w = v.mul(hi);
            *v = v.mul(lo);
        }
    }
    out
}

/// Evaluate a base-field column without materializing a row-sized eq
/// table. Reuse the same low weights across all blocks, including the tail.
pub(crate) fn eq_dot(
    point: &[F],
    rows: usize,
    read: impl Fn(usize) -> Option<u64> + Sync,
) -> Option<F> {
    let (low, high) = point.split_at(point.len().min(8));
    let weights = eq_table(low);
    let block = |i: usize| {
        let start = i * weights.len();
        let mut sums = [0u128; 4];
        for (u, w) in (start..rows).zip(&weights) {
            let x = read(u)?;
            if x != 0 {
                // At most 256 canonical products per residue.
                for (dst, k) in sums.iter_mut().zip(w.0) {
                    *dst += u128::from(x) * u128::from(k);
                }
            }
        }
        Some(F(sums.map(spliff_core::field::red128_p60)))
    };
    if high.is_empty() {
        return block(0);
    }
    let mut parts = vec![F::ZERO; rows.div_ceil(weights.len())];
    if rows >= 8192 {
        parts.par_iter_mut().enumerate().try_for_each(|(i, dst)| {
            *dst = block(i)?;
            Some(())
        })?;
    } else {
        for (i, dst) in parts.iter_mut().enumerate() {
            *dst = block(i)?;
        }
    }
    Some(F::sum_products(parts.into_iter().zip(eq_table(high))))
}

#[test]
fn factored_weights_match_literal_tables() {
    let mut tr = Transcript::new(&[93; 32], &[9; 32]);
    for rows in [1usize, 39, 256, 257, 9001] {
        let bits = rows.next_power_of_two().ilog2();
        let x: Vec<_> = (0..bits).map(|_| tr.draw_e4(b"x")).collect();
        let y: Vec<_> = (0..bits).map(|_| tr.draw_e4(b"y")).collect();
        let weights = eq_table(&x);
        let pair: Vec<_> = weights
            .iter()
            .zip(eq_table(&y))
            .map(|(&a, b)| a.mul(b))
            .collect();
        assert_eq!(paired_eq(&x, &y), pair);
        let read = |u| signed60(-(u as i128));
        let dot = weights[..rows]
            .iter()
            .enumerate()
            .fold(F::ZERO, |acc, (i, &a)| acc.add(a.scale(read(i))));
        assert_eq!(eq_dot(&x, rows, |u| Some(read(u))), Some(dot));
        assert_eq!(eq_dot(&x, rows, |u| (u + 1 < rows).then(|| read(u))), None);
    }
}

pub(crate) fn fill_link_rows<T: Send>(
    rows: &mut [T],
    fill: impl Fn((usize, &mut T)) + Send + Sync,
) {
    if rows.len() >= 16384 && rayon::current_num_threads() > 1 {
        rows.par_iter_mut()
            .enumerate()
            .with_min_len(1024)
            .for_each(fill);
    } else {
        rows.iter_mut().enumerate().for_each(fill);
    }
}

/// Validate the time permutation once. A boundary can join any two
/// regions, so split a state word wherever any input or output has a gap.
/// All region pairs then share the same word comparisons.
pub(crate) fn check_hotwire(
    s: &SrelBundle,
    l: &Layout,
    address: impl Fn(usize, usize, &[Chunk]) -> Option<u64>,
    read: impl Fn(usize, usize, usize, usize) -> u64 + Sync,
) -> Option<()> {
    let Some(hw) = &s.hotwire else {
        return Some(());
    };
    let mut order = vec![None; l.total];
    let width = hw.regions.first().map_or(0, |r| r.2.len());
    let mut breaks = vec![false; width];
    for (i, (id, ptr, start, end)) in hw.regions.iter().enumerate() {
        let t = *id as usize;
        for u in 0..l.n[t] {
            let j = usize::try_from(address(t, u, ptr)?).ok()?;
            if order.get_mut(j)?.replace((i, u)).is_some() {
                return None;
            }
        }
        for wires in [start, end] {
            if wires.len() != width {
                return None;
            }
            for (j, pair) in wires.windows(2).enumerate() {
                breaks[j + 1] |= pair[0].checked_add(1) != Some(pair[1]);
            }
        }
    }
    if width == 0 {
        return Some(());
    }
    let mut slices = Vec::new();
    let mut start = 0;
    for i in 1..=width {
        if i == width || i - start == 64 || breaks[i] {
            slices.push((start, i - start));
            start = i;
        }
    }
    let check = |pair: &[Option<(usize, usize)>]| {
        let (a, u) = pair[0]?;
        let (b, v) = pair[1]?;
        let from = &hw.regions[a];
        let to = &hw.regions[b];
        slices
            .iter()
            .all(|&(i, bits)| {
                read(from.0 as usize, u, from.3[i] as usize, bits)
                    == read(to.0 as usize, v, to.2[i] as usize, bits)
            })
            .then_some(())
    };
    if order.len() >= 4096 {
        order.par_windows(2).try_for_each(check)
    } else {
        order.windows(2).try_for_each(check)
    }
}

pub(crate) struct Matrix<'a> {
    s: &'a SrelBundle,
    pub(crate) l: &'a Layout,
    // K columns of M bits. Only the end of the whole column has padding.
    w: Vec<Vec<u64>>,
}

impl Drop for Matrix<'_> {
    fn drop(&mut self) {
        zeroize::Zeroize::zeroize(&mut self.w);
    }
}

impl<'a> Matrix<'a> {
    fn new(s: &'a SrelBundle, l: &'a Layout) -> Self {
        Self {
            s,
            l,
            w: vec![vec![0; l.m.div_ceil(64)]; l.k],
        }
    }
    fn index(&self, t: usize, u: usize) -> usize {
        self.l.offsets[t] + u / self.l.k * self.s.tables[t].num_wires as usize
    }
    #[inline]
    fn wire_bit(&self, t: usize, u: usize, wire: usize) -> u8 {
        bit(&self.w[u % self.l.k], self.index(t, u) + wire)
    }
    fn digit(&self, t: usize, u: usize, c: &Chunk) -> Option<usize> {
        let width = 1usize << c.log_width;
        let col = &self.w[u % self.l.k];
        let base = self.index(t, u) + c.base_wire as usize;
        let mut found = None;
        for i in (0..width).step_by(64) {
            let x = word_slice(col, base + i, width.min(64));
            if x != 0 {
                if found.is_some() || !x.is_power_of_two() {
                    return None;
                }
                found = Some(i + x.trailing_zeros() as usize);
            }
        }
        found
    }
    fn address(&self, t: usize, u: usize, ptr: &[Chunk]) -> Option<u64> {
        let mut addr = 0u64;
        for c in ptr.iter().rev() {
            addr = (addr << c.log_width) + self.digit(t, u, c)? as u64;
        }
        Some(addr)
    }
    fn fill(
        &mut self,
        backend: Option<&dyn FusedTableEngine>,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> Result<(), ProveError> {
        let mut public = 0;
        for (t, (spec, stream)) in self.s.tables.iter().zip(streams).enumerate() {
            if !spec.check_schedule() {
                return Err(ProveError::Layout);
            }
            if let Some(engine) = backend {
                let mut next = 0usize;
                let result =
                    engine.trace_table(spec, *stream, privacy, &mut |rows, pack, words| {
                        let end = next.checked_add(rows).ok_or(ProveError::Layout)?;
                        self.import_trace(t, next..end, pack, words, statement, public)?;
                        public += rows * spec.public_ties as usize;
                        next = end;
                        Ok(())
                    });
                match result {
                    Ok(()) if next == self.l.n[t] => continue,
                    Ok(()) => return Err(ProveError::Layout),
                    Err(ProveError::Unsupported) if next == 0 => (),
                    Err(e) => return Err(e),
                }
            }
            self.host_trace(t, *stream, statement, public)?;
            public += self.l.n[t] * spec.public_ties as usize;
        }
        check_hotwire(
            self.s,
            self.l,
            |t, u, ptr| self.address(t, u, ptr),
            |t, u, w, bits| word_slice(&self.w[u % self.l.k], self.index(t, u) + w, bits),
        )
        .ok_or(ProveError::InvalidRow)
    }
}

struct Sender<'a> {
    matrix: &'a Matrix<'a>,
    // Hiding sessions own their wire. Record clear messages only for a clear proof.
    messages: Option<Vec<F>>,
    sparse: Option<twist::Sparse>,
    polys: Vec<Product>,
    rounds: grid::Rounds,
    partials: Vec<F>,
}
impl<'a> Sender<'a> {
    fn new(matrix: &'a Matrix<'a>, clear: bool) -> Self {
        Self {
            matrix,
            messages: clear.then(Vec::new),
            sparse: None,
            polys: vec![],
            rounds: grid::Rounds::default(),
            partials: vec![],
        }
    }
    fn flush(&mut self, out: &mut Vec<u8>) {
        for v in self.messages.iter_mut().flat_map(|wire| wire.drain(..)) {
            for x in v.0 {
                out.extend(x.to_le_bytes());
            }
        }
    }
}
impl Channel for Sender<'_> {
    fn value(&mut self, q: Query<'_>) -> Option<F> {
        let m = self.matrix;
        let v = match q {
            Query::Rom(id, j, pt) => {
                let rom = &m.s.shout_roms[id];
                let t = rom.reader_table as usize;
                eq_dot(pt, m.l.n[t], |u| {
                    let addr = m.address(t, u, &rom.addr_chunks)? as usize;
                    Some(signed60(rom.value_cols[j][addr].into()))
                })?
            }
            Query::Memory(id, offset, pt) => {
                let values = m.memory(id, offset)?;
                eq_dot(pt, values.len(), |u| Some(values[u]))?
            }
            Query::Virtual(i, pt) => {
                let hw = m.s.hotwire.as_ref()?;
                // The shared protocol reuses this evaluation for the source
                // limb equality, with the same row point and no second claim.
                let v = hw.virtual_reads.get(i)?;
                let t = v.source_table as usize;
                let ptr = &hw.regions.iter().find(|r| r.0 == v.source_table)?.1;
                let values = m.memory(v.target_space as usize, *m.l.shifts.get(i)?)?;
                eq_dot(pt, m.l.n[t], |u| {
                    values.get(m.address(t, u, ptr)? as usize).copied()
                })?
            }
            Query::At(i, j) => *self.polys.get(i)?.cols.get(j)?.first()?,
            Query::Partial(op, a) => {
                if a == 0 {
                    self.partials = partials::matrix(op, m);
                }
                self.partials[a]
            }
        };
        if let Some(wire) = &mut self.messages {
            wire.push(v);
        }
        Some(v)
    }
    fn start(&mut self, work: Work<'_>) -> Option<()> {
        self.polys.clear();
        let m = self.matrix;
        self.polys = match work {
            Work::Index(terms, pt) => m.histograms(terms, pt)?,
            Work::Address(i, reads) => {
                if let Some(wire) = &mut self.messages {
                    wire.reserve(
                        3 * spliff_verify::links::fold::width(&m.s.twist_memories[i].addr_chunks),
                    );
                }
                self.sparse = Some(m.sparse(i, reads)?);
                vec![]
            }
            Work::Time => {
                let (a, v) = self.sparse.take()?.time();
                vec![Product::pair(a, v)]
            }
            Work::Rows(rows) => m.products(rows),
            Work::Projection(j, eta, beta, z) => {
                let left = j.transpose(eta);
                let mut right = vec![F::ZERO; left.len()];
                right.par_iter_mut().zip(z).for_each(|(dst, row)| {
                    *dst = beta
                        .iter()
                        .zip(row)
                        .fold(F::ZERO, |v, (&b, &x)| v.add(b.scale(signed60(x.into()))));
                });
                vec![Product::pair(left, right)]
            }
        };
        if let Some(wire) = &mut self.messages {
            let max_rows = self
                .polys
                .iter()
                .map(|p| p.cols[0].len())
                .max()
                .unwrap_or(1);
            let degree = self.polys.iter().map(|p| p.cols.len()).max().unwrap_or(0);
            wire.reserve((degree + 1) * max_rows.ilog2() as usize);
        }
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<F>> {
        self.round_with_claim(d, Vec::new(), None)
    }
    fn round_with_claim(&mut self, d: usize, mut grid: Vec<F>, claim: Option<F>) -> Option<Vec<F>> {
        let y = if let Some(st) = &mut self.sparse {
            grid.clear();
            grid.extend(st.round());
            grid
        } else {
            self.rounds
                .evaluate(&mut grid, d, claim, &self.polys, &())?;
            grid
        };
        if let Some(wire) = &mut self.messages {
            wire.extend_from_slice(&y);
        }
        Some(y)
    }
    fn bind(&mut self, x: F) {
        if let Some(st) = &mut self.sparse {
            st.bind(x);
        } else {
            let entries: usize = self.polys.iter().flat_map(|p| &p.cols).map(Vec::len).sum();
            if entries < 2048 || self.polys.len() == 1 {
                for p in &mut self.polys {
                    p.bind(x);
                }
            } else {
                self.polys.par_iter_mut().for_each(|p| p.bind(x));
            }
        }
    }
}

/// Public CPU reference implementation. Reuses the same proof schedule
/// and folded opening for all tables, even across backend panel boundaries.
pub fn prove(
    s: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
) -> Result<Vec<u8>, ProveError> {
    execute(None, s, statement, streams, PrivacyMode::default(), false).map(|v| v.0)
}

pub fn prove_with_engine(
    engine: &dyn FusedTableEngine,
    s: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
) -> Result<Vec<u8>, ProveError> {
    execute(Some(engine), s, statement, streams, privacy, false).map(|v| v.0)
}

/// Obtain the actual protocol fold, including pre-alpha link challenges,
/// for a standalone closure. This exposes witness combinations to the caller.
pub fn stage1(
    engine: &dyn FusedTableEngine,
    s: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
) -> Result<GlobalFold, ProveError> {
    execute(Some(engine), s, statement, streams, privacy, true)?
        .1
        .ok_or(ProveError::Layout)
}

fn execute(
    backend: Option<&dyn FusedTableEngine>,
    s: &SrelBundle,
    statement: &[u8],
    streams: &[&dyn TableInputStream],
    privacy: PrivacyMode,
    fold_only: bool,
) -> Result<(Vec<u8>, Option<GlobalFold>), ProveError> {
    use spliff_verify::links::fold::{alpha, MAGIC};
    let explicit_private_router = matches!(
        s.name.as_str(),
        "qwen4-35b-a3b/routed-private"
            | "qwen4-35b-a3b/routed-public"
            | "qwen4-35b-a3b/unbound-replay-private"
            | "qwen4-35b-a3b/unbound-replay-public"
    );
    if (!fold_only && !spliff_verify::links::required(s)) || explicit_private_router {
        return Err(ProveError::Unsupported);
    }
    let n = streams
        .iter()
        .map(|st| usize::try_from(st.total_rows()).map_err(|_| ProveError::Layout))
        .collect::<Result<_, _>>()?;
    let l = Layout::new(s, n, statement).ok_or(ProveError::Layout)?;
    let mut m = Matrix::new(s, &l);
    m.fill(backend, streams, statement, privacy)?;
    let vk = s.vk_digest();
    let mut tr = l.begin(&vk, statement);
    let mut out = MAGIC.to_vec();
    out.extend(vk);
    out.extend(blake3::hash(statement).as_bytes());
    for &n in &l.n {
        out.extend((n as u64).to_le_bytes());
    }
    let (j, y, gram, images) = m.commit(backend, privacy, &mut tr, &mut out)?;
    let mut io = Sender::new(&m, true);
    let op = if protocol::non_linear(s) {
        let op = protocol::links(s, &l, &mut tr, &mut io).ok_or(ProveError::Sumcheck)?;
        io.flush(&mut out);
        Some(op)
    } else {
        None
    };
    let coins = alpha(&mut tr, l.k);
    let z = m
        .fold(&coins, privacy, &mut tr, &mut out, fold_only)
        .ok_or(ProveError::InvalidRow)?;
    if let Some(op) = op {
        op.tie(&l, &coins, &z).ok_or(ProveError::Sumcheck)?;
        if !fold_only {
            protocol::projection(&mut io, &mut tr, &j, &y, &coins, &z)
                .ok_or(ProveError::Sumcheck)?;
            io.flush(&mut out);
        }
    }
    Ok((
        out,
        fold_only.then_some(GlobalFold {
            images,
            gram,
            y,
            alpha: coins,
            z,
        }),
    ))
}

/// Append `count` uniform E4 pads to the vector about to be committed.
/// Each coefficient is drawn below P60 from the OS and stored as four
/// centered 15-bit digits, so the committed residue is exactly uniform.
pub(crate) fn draw_pads(x: &mut Vec<i64>, count: usize) -> Result<(), ProveError> {
    use spliff_core::field::P60;
    use spliff_verify::sumcheck::LIMBS;
    const MASK: u64 = (1 << 60) - 1;
    let mut bytes = zeroize::Zeroizing::new(vec![0u8; 8 * 4 * count]);
    getrandom::fill(&mut bytes).map_err(|_| ProveError::Entropy)?;
    x.reserve(4 * LIMBS * count);
    for chunk in bytes.chunks_exact(8) {
        let mut v = u64::from_le_bytes(chunk.try_into().unwrap()) & MASK;
        while v >= P60 {
            let mut retry = zeroize::Zeroizing::new([0u8; 8]);
            getrandom::fill(&mut retry[..]).map_err(|_| ProveError::Entropy)?;
            v = u64::from_le_bytes(*retry) & MASK;
        }
        x.extend((0..LIMBS).map(|j| ((v >> (15 * j)) & 32767) as i64 - 16384));
    }
    Ok(())
}

/// The pads as the matrix rows of `small_links::tie` read them.
fn pad_values(coords: &[i64]) -> Vec<F> {
    use spliff_core::field::{add60, mul60};
    use spliff_verify::{
        small_links::PAD_COORDS,
        sumcheck::{DIGITS, LIMBS},
    };
    coords
        .chunks_exact(PAD_COORDS)
        .map(|pad| {
            F(core::array::from_fn(|i| {
                DIGITS
                    .into_iter()
                    .zip(&pad[i * LIMBS..])
                    .fold(0, |v, (d, &x)| add60(v, mul60(d, signed60(x.into()))))
            }))
        })
        .collect()
}

/// Commit the direct witness from the same checked column that will
/// answer the link queries after the first transcript barrier.
pub(crate) fn direct_matrix<'a>(
    s: &'a SrelBundle,
    l: &'a Layout,
    streams: &[&dyn TableInputStream],
    statement: &[u8],
    x: &mut Vec<i64>,
) -> Result<Matrix<'a>, ProveError> {
    if l.k != 1 {
        return Err(ProveError::Layout);
    }
    let mut m = Matrix::new(s, l);
    m.fill(None, streams, statement, PrivacyMode::default())?;
    for (i, &word) in m.w[0].iter().enumerate() {
        x.extend((0..(l.m - i * 64).min(64)).map(|j| ((word >> j) & 1) as i64));
    }
    Ok(m)
}

pub(crate) fn direct(
    sys: &mut spliff_verify::relation::System,
    m: &Matrix<'_>,
    tr: &mut Transcript,
    x: &[i64],
    pads: usize,
) -> Option<Vec<(Slot8, Slot8)>> {
    let (s, l) = (m.s, m.l);
    if l.m != sys.coords {
        return None;
    }
    let end = l.m + pads * spliff_verify::small_links::PAD_COORDS;
    let pads = pad_values(x.get(l.m..end)?);
    let mut io = Sender::new(m, false);
    let mut sess = protocol::Session::prove(&mut io, &pads);
    spliff_verify::small_links::tie(sys, s, l, tr, &mut sess)?;
    if sess.pads() != pads.len() || sys.coords != end {
        return None;
    }
    Some(crate::pcs::E4Sink::from(sess.wire).finish())
}
