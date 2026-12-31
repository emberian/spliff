//! One column number is shared by every table and panel. Column a
//! holds rows p*K+a, so the low bits of the row challenge always select
//! the column, including the last (partially populated) panel.
use alloc::{vec, vec::Vec};
use spliff_core::{
    b4, field::B4_RANK, B4Ring, OneHotChunkSpec as Chunk, SrelBundle, TableSpec, Transcript, B4_N,
};
pub const TAU: usize = 18;
pub type Row = [i16; TAU];
pub const MAGIC: &[u8; 8] = b"SPLL60\x02\0";

pub struct Layout {
    pub n: Vec<usize>,
    pub k: usize,
    pub m: usize,
    pub offsets: Vec<usize>,
    pub chunks: Vec<Vec<Chunk>>,
    pub total: usize,
    pub index_bits: usize,
    pub row_bits: usize,
    /// First invalid low-chunk entry for an unaligned offset.
    pub windows: Vec<(usize, Chunk, usize)>,
    /// Per virtual port, zero for explicit lane descriptors.
    pub shifts: Vec<usize>,
}
pub fn bits(n: usize) -> usize {
    n.next_power_of_two().ilog2() as usize
}
pub fn width(chunks: &[Chunk]) -> usize {
    chunks.iter().map(|c| c.log_width as usize).sum()
}
impl Layout {
    pub fn new(s: &SrelBundle, n: Vec<usize>, stmt: &[u8]) -> Option<Self> {
        let layout = Self::for_folded(s, n, stmt, false)?;
        // Only the explicit B4 image ABI addresses a full column by u32.
        (layout.m <= u32::MAX as usize).then_some(layout)
    }

    /// Count real cone coordinates, including padding complements. Tensor
    /// alignment gaps contribute no bits. A partial table doubles physical
    /// wires in every panel, including the preceding complete ones.
    pub fn gram_rows(&self, s: &SrelBundle) -> Option<u64> {
        self.count_cone_rows(s, true)
    }

    /// Number of bits emitted by `visit_v` across all explicit panels.
    pub fn explicit_gram_rows(&self, s: &SrelBundle) -> Option<u64> {
        self.count_cone_rows(s, false)
    }

    fn count_cone_rows(&self, s: &SrelBundle, folded: bool) -> Option<u64> {
        if self.k == 0 || self.n.len() != s.tables.len() {
            return None;
        }
        self.n
            .iter()
            .zip(&s.tables)
            .try_fold(0u64, |total, (&n, spec)| {
                let v = crate::folded::table_v_count(spec, false);
                let panels = n.div_ceil(self.k) as u64;
                let mut rows = panels.checked_mul(v as u64)?;
                if n % self.k != 0 {
                    // Explicit visit_v adds the complements only on the last panel.
                    let copies = if folded { panels } else { 1 };
                    rows = rows.checked_add(copies.checked_mul(u64::from(spec.num_wires))?)?;
                }
                total.checked_add(rows)
            })
    }

    /// SPLL60 keeps its four-byte entries for every previously representable
    /// cone. The public shape unambiguously selects eight bytes above that.
    pub fn gram_entry_bytes(&self, s: &SrelBundle) -> Option<usize> {
        let rows = self.explicit_gram_rows(s)?;
        (rows < spliff_core::field::P60 / 2).then_some(if rows > u64::from(u32::MAX) {
            8
        } else {
            4
        })
    }

    /// Wider columns are opt-in for linked PM60 receipts. Keep the
    /// explicit response and the small direct layout on their original K.
    pub fn for_folded(s: &SrelBundle, n: Vec<usize>, stmt: &[u8], wide: bool) -> Option<Self> {
        let k = if wide {
            if *n.iter().max()? <= 512 || !s.has_link_protocol() {
                return None;
            }
            1024
        } else {
            (*n.iter().max()?).min(128).next_power_of_two()
        };
        Self::with_arity(s, n, stmt, k)
    }

    /// B4 selects a common K from the public table geometry before
    /// computing offsets, virtual address dimensions and headroom.
    pub(crate) fn with_arity(s: &SrelBundle, n: Vec<usize>, stmt: &[u8], k: usize) -> Option<Self> {
        if !k.is_power_of_two()
            || k > 1024
            || n.len() != s.tables.len()
            || n.is_empty()
            || n.contains(&0)
            || n.iter().try_fold(0usize, |sum, &x| sum.checked_add(x))?
                > crate::folded::MAX_ACTIVE_ROWS
        {
            return None;
        }
        let row_bits = bits(*n.iter().max()?);
        let (mut m, mut public) = (0usize, 0usize);
        let mut offsets = vec![];
        let mut chunks = vec![vec![]; n.len()];
        let mut register = |t: usize, cc: &[Chunk]| -> Option<usize> {
            let w = s.tables.get(t)?.num_wires as usize;
            for &c in cc {
                if c.log_width >= 30 || (c.base_wire as usize).checked_add(1 << c.log_width)? > w {
                    return None;
                }
                if !chunks[t].contains(&c) {
                    chunks[t].push(c);
                }
            }
            Some(width(cc))
        };
        for (t, spec) in s.tables.iter().enumerate() {
            let w = spec.num_wires as usize;
            if w < 2 || spec.public_ties as usize > w - 2 {
                return None;
            }
            public = public.checked_add(n[t].checked_mul(spec.public_ties as usize)?)?;
            offsets.push(m);
            m = m.checked_add(n[t].div_ceil(k).checked_mul(w)?)?;
            register(t, &spec.onehot_chunks)?;
            for g in &spec.constraints {
                if !g.wires_in_range(spec.num_wires) || !g.folded_headroom_ok(k) {
                    return None;
                }
            }
        }
        // Bounds are on integer encodings and the two-level projection,
        // independent of the old direct-opening coordinate limit.
        if m.checked_next_power_of_two().is_none() {
            return None;
        }
        crate::relation::check_app_statement(s, &n, public, stmt)?;
        // Unary ROMs contribute pointer constraints only. Every claim
        // produced by the non-linear protocol must have a physical user.
        use spliff_core::srel::WireLink;
        let mut rom_used: Vec<_> = s.shout_roms.iter()
            .map(|r| vec![false; if r.addr_chunks.len() < 2 { 0 } else { r.value_cols.len() }])
            .collect();
        let mut memory_used = vec![false; s.twist_memories.len()];
        let mut index_bits = 0;
        for r in &s.shout_roms {
            let b = register(r.reader_table as usize, &r.addr_chunks)?;
            if b != r.log_entries as usize
                || !r.values_are_read()
                || r.value_cols.iter().any(|v| {
                    v.len().checked_ilog2() != Some(b as u32) || !v.len().is_power_of_two()
                })
            {
                return None;
            }
            if r.addr_chunks.len() >= 2 {
                index_bits = index_bits.max(b);
            }
        }
        for mem in &s.twist_memories {
            let t = mem.accessor_table as usize;
            let b = register(t, &mem.addr_chunks)?;
            if b > mem.log_cells as usize
                || b > 64
                || mem.block_words == 0
                || mem
                    .delta_wires
                    .iter()
                    .any(|&(i, _)| i >= s.tables[t].num_wires)
            {
                return None;
            }
        }
        let mut total = 0usize;
        let mut windows = vec![];
        let mut shifts = vec![];
        if let Some(hw) = &s.hotwire {
            let mut operand_used = vec![false; hw.virtual_reads.len()];
            for &link in &hw.bindings {
                let mut valid = true;
                link.visit(s, |spliff_core::srel::Port(t, r, w), bits| {
                    let i = t as usize;
                    valid &= i < n.len()
                        && (r as usize) < n[i]
                        && w.checked_add(bits)
                            .is_some_and(|end| end <= s.tables[i].num_wires);
                })?;
                if !valid {
                    return None;
                }
                // visit checked descriptor indices, limb widths and origins.
                match link {
                    WireLink::Rom(i, j, ..) => rom_used[i as usize][j as usize] = true,
                    WireLink::Memory(i, ..) => memory_used[i as usize] = true,
                    WireLink::Virtual { read_index, .. } => operand_used[read_index as usize] = true,
                    _ => {}
                }
            }
            if operand_used.contains(&false) {
                return None;
            }
            if !hw.regions.is_empty() || !hw.virtual_reads.is_empty() {
                let lanes = hw.regions.first()?.2.len();
                let mut seen = vec![false; n.len()];
                for (id, ptr, start, end) in &hw.regions {
                    let t = *id as usize;
                    let b = register(t, ptr)?;
                    if b > 64
                        || seen[t]
                        || start.len() != lanes
                        || end.len() != lanes
                        || start.iter().chain(end).any(|&i| i >= s.tables[t].num_wires)
                    {
                        return None;
                    }
                    seen[t] = true;
                    total = total.checked_add(n[t])?;
                }
                total.checked_next_power_of_two()?;
                index_bits = index_bits.max(bits(total));
                for v in &hw.virtual_reads {
                    let mem = s.twist_memories.get(v.target_space as usize)?;
                    let t = mem.accessor_table as usize;
                    if !*seen.get(v.source_table as usize)?
                        || v.word_offset >= mem.block_words
                        || n[t] < total
                    {
                        return None;
                    }
                    index_bits = index_bits.max(bits(n[t])).max(bits(k));
                    // Osaka uses one descriptor per lane, all sharing a
                    // block index. Otherwise the port indexes a window of
                    // cells at base + offset (Hotwire Eq. 7).
                    let lanes: Vec<_> = s
                        .twist_memories
                        .iter()
                        .enumerate()
                        .filter(|(_, other)| {
                            other.accessor_table == mem.accessor_table
                                && other.log_cells == mem.log_cells
                                && other.addr_chunks == mem.addr_chunks
                                && other.block_words == mem.block_words
                        })
                        .map(|(i, _)| i)
                        .collect();
                    let offset = v.word_offset as usize;
                    let shift = if lanes.len() == mem.block_words as usize
                        && lanes[offset] == v.target_space as usize
                    {
                        0
                    } else {
                        offset
                    };
                    if shift > 0 {
                        let c = *mem.addr_chunks.first()?;
                        let size = 1usize << c.log_width;
                        if shift >= size {
                            return None;
                        }
                        windows.push((t, c, size - shift));
                    }
                    shifts.push(shift);
                }
            }
        }
        if memory_used.contains(&false) || rom_used.iter().any(|cols| cols.contains(&false)) {
            return None;
        }
        Some(Self {
            n,
            k,
            m,
            offsets,
            chunks,
            total,
            index_bits,
            row_bits,
            windows,
            shifts,
        })
    }
    /// The explicit reference uses conservative Euclidean caps, with
    /// the same integer inequalities on both sides of the transcript.
    pub fn check_y(&self, y: &[i32]) -> Option<()> {
        use super::bin1::R;
        if y.len() != self.k * R {
            return None;
        }
        for col in y.chunks_exact(R) {
            if col.iter().map(|&x| i128::from(x).pow(2)).sum::<i128>()
                > 256i128.pow(2) * self.m as i128
            {
                return None;
            }
        }
        Some(())
    }
    pub fn check_z(&self, z: &[Row]) -> Option<()> {
        if z.len() != self.m {
            return None;
        }
        let mut norms = [0i128; TAU];
        for row in z {
            for (&v, norm) in row.iter().zip(&mut norms) {
                if v.unsigned_abs() as usize > 127 * self.k {
                    return None;
                }
                *norm += i128::from(v).pow(2);
            }
        }
        let cap = 4 * 127i128.pow(2) * self.k as i128 * self.m as i128;
        norms.iter().all(|&n| n <= cap).then_some(())
    }
    pub fn begin(&self, vk: &[u8; 32], statement: &[u8]) -> Transcript {
        let mut tr = Transcript::new(blake3::hash(b"spliff/explicit-links/v2").as_bytes(), vk);
        tr.absorb_bytes(b"statement", statement);
        for &n in &self.n {
            tr.absorb_u64(n as u64)
        }
        tr
    }
}
pub fn alpha(tr: &mut Transcript, k: usize) -> Vec<Row> {
    let mut rng = blake3::Hasher::new_keyed(&tr.squeeze_digest(b"shared-alpha")).finalize_xof();
    let mut a = vec![[0; TAU]; k];
    let mut bytes = [0; 1024];
    let mut pos = bytes.len();
    for x in a.iter_mut().flatten() {
        loop {
            if pos == bytes.len() {
                rng.fill(&mut bytes);
                pos = 0;
            }
            let b = bytes[pos];
            pos += 1;
            if b != 255 {
                *x = i16::from(b) - 127;
                break;
            }
        }
    }
    a
}

#[cfg(test)]
#[test]
fn buffered_alpha_preserves_rejection_order() {
    let mut tr = Transcript::cascade();
    let got = alpha(&mut tr.clone(), 128);
    let mut rng = blake3::Hasher::new_keyed(&tr.squeeze_digest(b"shared-alpha")).finalize_xof();
    for &x in got.iter().flatten() {
        let mut b = [255];
        while b[0] == 255 {
            rng.fill(&mut b);
        }
        assert_eq!(x, i16::from(b[0]) - 127);
    }
}

/// Return the canonical frequency-domain image, in [rank, prime, slot] order.
pub fn image(key: &[B4Ring], x: impl Iterator<Item = i16>) -> Vec<u32> {
    let mut sums = vec![[0u128; 2 * B4_N]; B4_RANK];
    let mut x = x.map(i32::from);
    for keys in key.chunks_exact(B4_RANK) {
        let a = b4::spectrum(&mut x);
        for (sum, k) in sums.iter_mut().zip(keys) {
            for i in 0..B4_N {
                sum[i] += u128::from(a.p1[i]) * u128::from(k.p1[i]);
                sum[i + B4_N] += u128::from(a.p2[i]) * u128::from(k.p2[i]);
            }
        }
    }
    sums.iter()
        .flatten()
        .enumerate()
        .map(|(i, &v)| (v % u128::from(b4::PRIMES[i / B4_N % 2])) as u32)
        .collect()
}

/// V contains physical bits, genuine virtual bit rows, and the two
/// Boolean forms f, a+b-2f for each equation f=a*b. One-hot and ROM
/// equations are ports, hence do not increase the Gram dimension.
pub fn visit_v(
    spec: &TableSpec,
    partial: bool,
    mut at: impl FnMut(usize) -> i64,
    mut emit: impl FnMut(i64),
) -> Option<()> {
    for i in 0..spec.num_wires as usize {
        emit(at(i));
        // Mixed last panel: active - bit is Boolean iff no bit
        // is set in a padded column. Wire one is the active mask.
        if partial {
            emit(at(1).checked_sub(at(i))?);
        }
    }
    for g in &spec.constraints {
        if g.is_linear() {
            continue;
        }
        if let Some(product) = g.bilinear() {
            for mut form in product.cone_forms() {
                emit(form.try_fold(0i64, |sum, (i, c)| {
                    sum.checked_add(c.checked_mul(at(i as usize))?)
                })?);
            }
            continue;
        }
        let mut f = 0i64;
        for (i, c) in g.coefficients() {
            f = f.checked_add(c.checked_mul(at(i as usize))?)?;
        }
        emit(f);
        if let Some((a, b)) = g.mul_pair {
            emit(at(a as usize).checked_add(at(b as usize))?.checked_sub(f.checked_mul(2)?)?);
        }
    }
    Some(())
}

pub fn check_fold(
    s: &SrelBundle,
    l: &Layout,
    statement: &[u8],
    alpha: &[Row],
    z: &[Row],
    g: &[u64],
) -> Option<()> {
    let mut public = 0;
    let mut sums = [0i128; TAU];
    let mut gram = [[0i128; TAU]; TAU];
    let mut v: Vec<Vec<i64>> = vec![vec![]; TAU];
    for (t, spec) in s.tables.iter().enumerate() {
        let w = spec.num_wires as usize;
        let pt = spec.public_ties as usize;
        for p in 0..l.n[t].div_ceil(l.k) {
            let live = (l.n[t] - p * l.k).min(l.k);
            let base = l.offsets[t] + p * w;
            let row = &z[base..base + w];
            for j in 0..TAU {
                let at = |i: usize| i64::from(row[i][j]);
                if at(0) != 0 || at(1) != alpha[..live].iter().map(|a| i64::from(a[j])).sum::<i64>()
                {
                    return None;
                }
                for i in 0..pt {
                    let mut expect = 0;
                    for (a, coin) in alpha[..live].iter().enumerate() {
                        let bit = public + (p * l.k + a) * pt + i;
                        if statement[bit / 8] >> (bit % 8) & 1 != 0 {
                            expect += i64::from(coin[j])
                        }
                    }
                    if expect != at(2 + i) {
                        return None;
                    }
                }
                for c in &l.chunks[t] {
                    let b = c.base_wire as usize;
                    if (b..b + (1 << c.log_width)).map(at).sum::<i64>() != at(1) {
                        return None;
                    }
                }
                for &(_, c, limit) in l.windows.iter().filter(|x| x.0 == t) {
                    let b = c.base_wire as usize;
                    if (b + limit..b + (1 << c.log_width)).map(at).sum::<i64>() != 0 {
                        return None;
                    }
                }
                for gate in spec.constraints.iter().filter(|g| g.is_linear()) {
                    let sum = gate
                        .coefficients()
                        .map(|(i, c)| i128::from(at(i as usize)) * i128::from(c))
                        .sum::<i128>();
                    if sum != 0 {
                        return None;
                    }
                }
                v[j].clear();
                visit_v(spec, live != l.k, at, |x| v[j].push(x))?;
            }
            for j in 0..TAU {
                sums[j] += v[j].iter().map(|&x| i128::from(x)).sum::<i128>();
                for i in 0..=j {
                    let mut dot = 0i128;
                    for (&x, &y) in v[i].iter().zip(&v[j]) {
                        dot = dot.checked_add(i128::from(x) * i128::from(y))?;
                    }
                    gram[j][i] = gram[j][i].checked_add(dot)?;
                }
            }
        }
        public += l.n[t] * pt;
    }
    for a in 0..l.k {
        let mut ga = [0i128; TAU];
        for (&entry, coin) in g[a * l.k..][..l.k].iter().zip(alpha) {
            for (dst, &weight) in ga.iter_mut().zip(coin) {
                *dst += i128::from(entry) * i128::from(weight);
            }
        }
        for j in 0..TAU {
            sums[j] -= i128::from(g[a * l.k + a]) * i128::from(alpha[a][j]);
            for i in 0..=j {
                gram[j][i] = gram[j][i].checked_sub(ga[j] * i128::from(alpha[a][i]))?;
            }
        }
    }
    (sums == [0; TAU] && gram == [[0; TAU]; TAU]).then_some(())
}
