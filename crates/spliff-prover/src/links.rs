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
pub(crate) mod partials;
mod poly;
pub(crate) mod twist;
use poly::Product;
use twist::Twist;

/// Dense index, time and two-factor row terms share the PCS quadratic
/// kernel. A zero pair in either factor contributes zero on the whole grid.
pub(crate) fn quadratic_grid(a: &[F], b: &[F], degree: usize) -> Vec<F> {
    debug_assert_eq!(a.len(), b.len());
    let pairs = a.as_chunks::<2>().0.iter().zip(b.as_chunks::<2>().0);
    let grid = crate::pcs::pair_grid(pairs.filter_map(|(&[a, c], &[b, d])| {
        if (a == F::ZERO && c == F::ZERO) || (b == F::ZERO && d == F::ZERO) {
            None
        } else {
            Some([[a, b], [c, d]])
        }
    }));
    let mut out = Vec::with_capacity(degree + 1);
    out.extend(grid);
    // In a mixed row round the other terms may need a longer grid.
    let mut delta = grid[2].sub(grid[1]);
    let second = delta.sub(grid[1].sub(grid[0]));
    for i in 3..=degree {
        delta = delta.add(second);
        out.push(out[i - 1].add(delta));
    }
    out
}

#[inline]
fn bit(col: &[u64], index: usize) -> u8 {
    ((col[index / 64] >> (index % 64)) & 1) as u8
}

/// Read 1..=64 little-endian bits, including unaligned table boundaries.
#[inline]
fn word_slice(col: &[u64], index: usize, bits: usize) -> u64 {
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
fn write_row(col: &mut [u64], mut start: usize, mut bits: &[bool]) {
    while !bits.is_empty() {
        let shift = start % 64;
        let n = bits.len().min(64 - shift);
        let word = bits[..n].iter().rev().fold(0u64, |x, &b| 2 * x + u64::from(b));
        col[start / 64] |= word << shift;
        bits = &bits[n..];
        start += n;
    }
}

struct Matrix<'a> {
    s: &'a SrelBundle,
    l: &'a Layout,
    // K columns of M bits. Only the end of the whole column has padding.
    w: Vec<Vec<u64>>,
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
    fn check(&self) -> Option<()> {
        for t in 0..self.l.n.len() {
            for u in 0..self.l.n[t] {
                for c in &self.l.chunks[t] {
                    self.digit(t, u, c)?;
                }
                for &(_, c, limit) in self.l.windows.iter().filter(|x| x.0 == t) {
                    if self.digit(t, u, &c)? >= limit {
                        return None;
                    }
                }
            }
        }
        if let Some(hw) = &self.s.hotwire {
            let mut order = vec![None; self.l.total];
            for (i, (id, ptr, _, _)) in hw.regions.iter().enumerate() {
                let t = *id as usize;
                for u in 0..self.l.n[t] {
                    let j = usize::try_from(self.address(t, u, ptr)?).ok()?;
                    if order.get_mut(j)?.replace((i, u)).is_some() {
                        return None;
                    }
                }
            }
            for pair in order.windows(2) {
                let (a, u) = pair[0]?;
                let (b, v) = pair[1]?;
                let from = &hw.regions[a];
                let to = &hw.regions[b];
                if from.3.iter().zip(&to.2).any(|(&i, &j)| {
                    self.wire_bit(from.0 as usize, u, i as usize)
                        != self.wire_bit(to.0 as usize, v, j as usize)
                }) {
                    return None;
                }
            }
        }
        Some(())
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
                let width = spec.num_wires as usize;
                let mut row = vec![false; width];
                let mut next = 0;
                let result =
                    engine.trace_table(spec, *stream, privacy, &mut |rows, pack, words| {
                        if rows == 0 || rows > self.l.n[t] - next || !(1..=64).contains(&pack) {
                            return Err(ProveError::Layout);
                        }
                        let stride = (width * pack).div_ceil(256) * 8;
                        if words.len() != rows.div_ceil(pack) * stride {
                            return Err(ProveError::Layout);
                        }
                        for r in 0..rows {
                            let u = next + r;
                            let dst = self.index(t, u);
                            let src = (r / pack) * stride * 32 + (r % pack) * width;
                            for (i, x) in row.iter_mut().enumerate() {
                                let b = src + i;
                                *x = words[b / 32] >> (b % 32) & 1 != 0;
                            }
                            if !spec.check_assignment(&row) {
                                return Err(ProveError::InvalidRow);
                            }
                            write_row(&mut self.w[u % self.l.k], dst, &row);
                            for &bit in &row[2..2 + spec.public_ties as usize] {
                                if bit != (statement[public / 8] >> (public % 8) & 1 != 0) {
                                    return Err(ProveError::InvalidRow);
                                }
                                public += 1;
                            }
                        }
                        next += rows;
                        Ok(())
                    });
                match result {
                    Ok(()) if next == self.l.n[t] => continue,
                    Ok(()) => return Err(ProveError::Layout),
                    Err(ProveError::Unsupported) if next == 0 => (),
                    Err(e) => return Err(e),
                }
            }
            let pw = spec.public_ties.div_ceil(32) as usize;
            let mut p = vec![false; spec.public_ties as usize];
            let mut a = vec![false; spec.num_hints as usize];
            let batch = (1_048_576 / (a.len() + p.len()).max(1)).clamp(32, 4096);
            for start in (0..self.l.n[t]).step_by(batch) {
                let n = batch.min(self.l.n[t] - start);
                let pitch = n.div_ceil(32);
                let mut words = vec![0; n * pw];
                let mut hints = vec![0; a.len() * pitch];
                stream.fill_batch(start as u64, n, &mut words, &mut hints);
                for r in 0..n {
                    for (i, v) in p.iter_mut().enumerate() {
                        *v = words[r * pw + i / 32] >> (i % 32) & 1 != 0;
                        if *v != (statement[public / 8] >> (public % 8) & 1 != 0) {
                            return Err(ProveError::InvalidRow);
                        }
                        public += 1;
                    }
                    for (i, v) in a.iter_mut().enumerate() {
                        *v = hints[i * pitch + r / 32] >> (r % 32) & 1 != 0;
                    }
                    let bits = spec.checked_row(&p, &a).ok_or(ProveError::InvalidRow)?;
                    let u = start + r;
                    let b = self.index(t, u);
                    write_row(&mut self.w[u % self.l.k], b, &bits);
                }
            }
        }
        self.check().ok_or(ProveError::InvalidRow)
    }
}

struct Sender<'a> {
    matrix: &'a Matrix<'a>,
    messages: Vec<F>,
    sparse: Option<twist::Sparse>,
    polys: Vec<Product>,
    partials: Vec<F>,
}
impl<'a> Sender<'a> {
    fn new(matrix: &'a Matrix<'a>) -> Self {
        Self {
            matrix,
            messages: vec![],
            sparse: None,
            polys: vec![],
            partials: vec![],
        }
    }
    fn flush(&mut self, out: &mut Vec<u8>) {
        for v in self.messages.drain(..) {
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
                let mut sum = F::ZERO;
                for (u, y) in eq_table(pt).into_iter().take(m.l.n[t]).enumerate() {
                    let addr = m.address(t, u, &rom.addr_chunks)? as usize;
                    sum = sum.add(y.scale(signed60(rom.value_cols[j][addr].into())));
                }
                sum
            }
            Query::Memory(id, offset, pt) => eq_table(pt)
                .iter()
                .zip(m.memory(id, offset)?)
                .fold(F::ZERO, |a, (&x, y)| a.add(x.scale(y))),
            Query::Virtual(i, pt) => {
                let hw = m.s.hotwire.as_ref()?;
                // The shared protocol reuses this evaluation for the source
                // limb equality, with the same row point and no second claim.
                let v = hw.virtual_reads.get(i)?;
                let t = v.source_table as usize;
                let ptr = &hw.regions.iter().find(|r| r.0 == v.source_table)?.1;
                let values = m.memory(v.target_space as usize, *m.l.shifts.get(i)?)?;
                let mut sum = F::ZERO;
                for (u, y) in eq_table(pt).into_iter().take(m.l.n[t]).enumerate() {
                    sum = sum.add(y.scale(*values.get(m.address(t, u, ptr)? as usize)?));
                }
                sum
            }
            Query::At(i, j) => *self.polys.get(i)?.cols.get(j)?.first()?,
            Query::Partial(op, a) => {
                if a == 0 {
                    let mut weights = vec![];
                    op.visit(m.l, |i, v| weights.push((i, v)));
                    self.partials = partials::contract(&m.w, &weights);
                }
                self.partials[a]
            }
        };
        self.messages.push(v);
        Some(v)
    }
    fn start(&mut self, work: Work<'_>) -> Option<()> {
        self.polys.clear();
        let m = self.matrix;
        self.polys = match work {
            Work::Index(terms, pt) => m.histograms(terms, pt)?,
            Work::Address(i, reads) => {
                self.messages.reserve(
                    3 * spliff_verify::links::fold::width(&m.s.twist_memories[i].addr_chunks),
                );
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
        Some(())
    }
    fn round(&mut self, d: usize) -> Option<Vec<F>> {
        self.round_reusing(d, Vec::new())
    }
    fn round_reusing(&mut self, d: usize, mut grid: Vec<F>) -> Option<Vec<F>> {
        let y = if let Some(st) = &mut self.sparse {
            grid.clear();
            grid.extend(st.round());
            grid
        } else {
            self.polys
                .par_iter()
                .map(|term| term.round(d))
                .reduce_with(poly::plus)?
        };
        self.messages.extend_from_slice(&y);
        Some(y)
    }
    fn bind(&mut self, x: F) {
        if let Some(st) = &mut self.sparse {
            st.bind(x);
        } else {
            self.polys.par_iter_mut().for_each(|p| p.bind(x));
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
    execute(
        None,
        s,
        statement,
        streams,
        PrivacyMode::ZkConstantTime,
        false,
    )
    .map(|v| v.0)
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
    let mut io = Sender::new(&m);
    let op = if protocol::non_linear(s) {
        let op = protocol::links(s, &l, &mut tr, &mut io).ok_or(ProveError::Sumcheck)?;
        io.flush(&mut out);
        Some(op)
    } else {
        None
    };
    let coins = alpha(&mut tr, l.k);
    let z = m
        .fold(&coins, &mut tr, &mut out, fold_only)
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
    let mut bytes = vec![0u8; 8 * 4 * count];
    getrandom::fill(&mut bytes).map_err(|_| ProveError::Entropy)?;
    x.reserve(4 * LIMBS * count);
    for chunk in bytes.chunks_exact(8) {
        let mut v = u64::from_le_bytes(chunk.try_into().unwrap()) & MASK;
        while v >= P60 {
            let mut retry = [0u8; 8];
            getrandom::fill(&mut retry).map_err(|_| ProveError::Entropy)?;
            v = u64::from_le_bytes(retry) & MASK;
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

pub(crate) fn direct(
    sys: &mut spliff_verify::relation::System,
    s: &SrelBundle,
    l: &Layout,
    tr: &mut Transcript,
    x: &[i64],
    pads: usize,
) -> Option<Vec<(Slot8, Slot8)>> {
    // The direct layout is a single column, followed in x by the link
    // pads, then padding and the terminal bank.
    if l.k != 1 || l.m != sys.coords {
        return None;
    }
    let mut m = Matrix::new(s, l);
    for (word, values) in m.w[0].iter_mut().zip(x.get(..l.m)?.chunks(64)) {
        for (i, &value) in values.iter().enumerate() {
            if !(0..=1).contains(&value) {
                return None;
            }
            *word |= (value as u64) << i;
        }
    }
    m.check()?;
    let end = l.m + pads * spliff_verify::small_links::PAD_COORDS;
    let pads = pad_values(x.get(l.m..end)?);
    let mut io = Sender::new(&m);
    let mut sess = protocol::Session::prove(&mut io, &pads);
    spliff_verify::small_links::tie(sys, s, l, tr, &mut sess)?;
    if sess.pads() != pads.len() || sys.coords != end {
        return None;
    }
    Some(crate::pcs::E4Sink::from(sess.wire).finish())
}
