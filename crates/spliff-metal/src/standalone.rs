//! Standalone B4 and PM60 use one logical row per column, up to 1024 columns,
//! and a single global Gram. Keep W in shared storage across challenges.
use crate::{
    gpu::{cone_groups, encode_dense, fill_inputs, input_words, TracePlan},
    plan, pm60,
    runtime::{wipe, Buffer, Job, Kernel, Pool},
};
use spliff_core::{b4, Ring60, SrelBundle};
use spliff_cpu::cone::{Cone, XOR};
use spliff_prover::{
    stage1::{FoldRow, FoldedLayout, ResidentFold, TensorBin1, W0Contraction, W0Source, BIN1_R},
    ProveError, TableInputStream,
};

mod wide_hints;

type Proof<T> = Result<T, ProveError>;
const STANDALONE: u32 = u32::MAX;
pub(super) const FOLD_TAU: usize = 18;
const _: FoldRow = [0; FOLD_TAU];
const _: () = assert!(BIN1_R == 768 && BIN1_R == 12 * spliff_core::PM60_D);

// A no-copy output can already contain witness data when a command fails.
// Keep it guarded until all checks pass and the caller takes ownership.
struct Output<T: Copy> {
    data: Vec<T>,
    needs_scrub: bool,
}

impl<T: Copy> Output<T> {
    fn take(&mut self) -> Vec<T> {
        std::mem::take(&mut self.data)
    }
}

impl<T: Copy> Drop for Output<T> {
    fn drop(&mut self) {
        if self.needs_scrub && self.data.capacity() != 0 {
            let bytes = self.data.capacity() * std::mem::size_of::<T>();
            self.data.clear();
            // SAFETY: exclusive storage, including page padding, with no live T.
            unsafe { wipe(self.data.as_mut_ptr().cast(), bytes) };
        }
    }
}

// SAFETY: T is a packed array of integers without padding, all bit
// patterns valid. The closure waits for all writes before returning.
// Large page-aligned Vec allocations are shared directly. For a small or
// unaligned allocation the runtime provides its own shared buffer.
unsafe fn output<T: Copy + Default>(
    d: &Job<'_>,
    len: usize,
    stage: &str,
    write: impl FnOnce(&Buffer, &Pool) -> f64,
) -> Output<T> {
    let bytes = std::mem::size_of::<T>();
    assert!(bytes != 0 && bytes.is_multiple_of(4));
    let n = if len < 16384 / bytes {
        len
    } else {
        len.checked_next_multiple_of(16384 / (1usize << bytes.trailing_zeros().min(14)))
            .expect("bounded output size")
    };
    let mut out = Output {
        data: vec![T::default(); n],
        needs_scrub: d.needs_scrub,
    };
    let ptr = out.data.as_mut_ptr().cast::<u32>();
    // Drain the command's autorelease pool before releasing the no-copy buffer.
    let profile = std::env::var_os("SPLIFF_METAL_TIMINGS").is_some();
    let (gpu_ms, copied, copy_ms) = if let Some(buf) = d.shared(ptr, n * bytes / 4) {
        (write(&buf, &Pool::new()), 0, 0.)
    } else {
        let words = len * bytes / 4;
        let buf = d.buffer(words);
        let gpu_ms = write(&buf, &Pool::new());
        let copy = profile.then(std::time::Instant::now);
        ptr.cast::<u8>()
            .copy_from_nonoverlapping(buf.read(words).as_ptr().cast(), words * 4);
        (
            gpu_ms,
            words * 4,
            copy.map_or(0., |start| start.elapsed().as_secs_f64() * 1000.),
        )
    };
    if profile {
        eprintln!("metal {stage} gpu_ms={gpu_ms:.6} copy_bytes={copied} copy_ms={copy_ms:.6}");
    }
    out.data.truncate(len);
    out
}

pub(super) fn packed(d: &Job<'_>, fl: &FoldedLayout, words: &[u64]) -> Proof<Vec<u32>> {
    if fl.n.len() != 1 {
        return Err(ProveError::Unsupported);
    }
    let (wr, _, np) = fl.b4_geometry(0).ok_or(ProveError::Layout)?;
    if words.len() != np * fl.k * wr {
        return Err(ProveError::Layout);
    }
    let _pool = Pool::new();
    // SAFETY: the slice is u32-aligned, fully initialized and only read
    // by Metal. No command or borrowed buffer leaves this call.
    let raw = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u32>(), words.len() * 2) };
    let w =
        unsafe { d.shared(raw.as_ptr().cast_mut(), raw.len()) }.unwrap_or_else(|| d.upload(raw));
    images(d, fl, 0, &w)
}

fn images(d: &Job<'_>, fl: &FoldedLayout, t: usize, w: &Buffer) -> Proof<Vec<u32>> {
    let (wr, pack, np) = fl.b4_geometry(t).ok_or(ProveError::Layout)?;
    // A short stack has no contribution beyond its last physical panel.
    let blocks = wr.div_ceil(4) * if d.skip_zeros { np.min(pack) } else { pack };
    let cols = np.div_ceil(pack) * fl.k;
    let splits = blocks.div_ceil(32).min(8);
    let _pool = Pool::new();
    let shape = d.upload(&[
        wr.div_ceil(4) as u32 * 8,
        0,
        0,
        np as u32,
        pack as u32,
        2 * wr as u32,
        cols as u32,
        0,
        0,
        blocks as u32,
        splits as u32,
        STANDALONE,
        0,
        fl.k as u32,
        d.skip_zeros as u32,
    ]);
    let active = d.upload(&(0..blocks as u32).collect::<Vec<_>>());
    let tw = d.upload(&b4::simd_twiddles(b4::ROOTS));
    let mut key = d.buffer(blocks * 2 * b4::IMAGE);
    const TILE: usize = 128;
    for (i, tile) in b4::key_tiles(blocks, TILE).enumerate() {
        plan::native_key(&mut key, i * TILE, &tile);
    }
    let partial = d.buffer(if splits > 1 {
        splits * cols * b4::IMAGE
    } else {
        0
    });
    let empty = d.buffer(0);
    // SAFETY: all column, key and partial bounds follow from geometry.
    // No hot selectors or masks are referenced for the dense B4 stack.
    Ok(unsafe {
        output(d, cols * b4::IMAGE, "b4_commit", |cm, pool| {
            let mut cmd = d.commands(pool);
            encode_dense(
                &mut cmd,
                cols,
                splits,
                [&shape, w, &active, &tw, &key, &partial, &empty, cm],
            );
            cmd.commit().wait()
        })
        .take()
    })
}

struct State<'a> {
    d: Job<'a>,
    fl: &'a FoldedLayout,
    tables: Vec<Buffer>,
    gram: Output<u64>,
    widths: Vec<usize>,
    pcs: Option<pm60::Plan>,
    w0: crate::digits::Cache,
    projection_only: bool,
    b4: bool,
}

fn check_public(words: &[u32], ties: usize, statement: &[u8], base: usize) -> Proof<()> {
    if ties == 0 {
        return Ok(());
    }
    // The stream pads each row to a word. The statement has no row padding.
    let mut mismatch = 0;
    for (row, data) in words.chunks_exact(ties.div_ceil(32)).enumerate() {
        for (j, &word) in data.iter().enumerate() {
            let bit = base + row * ties + j * 32;
            let n = (ties - j * 32).min(32);
            let bytes = (bit % 8 + n).div_ceil(8);
            let mut buf = [0; 8];
            buf[..bytes].copy_from_slice(&statement[bit / 8..][..bytes]);
            let expected = (u64::from_le_bytes(buf) >> (bit % 8)) as u32;
            mismatch |= (word ^ expected) & (u32::MAX >> (32 - n));
        }
    }
    if mismatch != 0 {
        return Err(ProveError::InvalidRow);
    }
    Ok(())
}

pub(super) fn trace<'a>(
    d: Job<'a>,
    s: &SrelBundle,
    fl: &'a FoldedLayout,
    streams: &[&dyn TableInputStream],
    statement: &[u8],
    b4: bool,
) -> Proof<Box<dyn ResidentFold + 'a>> {
    let nt = s.tables.len();
    let k = fl.k;
    if nt == 0
        || streams.len() != nt
        || fl.n.len() != nt
        || fl.w_rings.len() != nt
        || fl.p_cnt.len() != nt
        || fl.sb_cnt.len() != nt
        || fl.has_partial.len() != nt
        || fl.c_pack.len() != nt
    {
        return Err(ProveError::Layout);
    }
    // Fold returns a checked signed i16 per wire. The shared prover
    // splits it into two PM60 digits for the wide linked opening.
    let wide = !b4 && k == 1024;
    if !k.is_power_of_two()
        || k > 1024
        || fl.z_digits != 1 + usize::from(wide)
        || !(6..=37).contains(&fl.log_j)
        || !(6..=fl.log_j).contains(&fl.w_bits_max)
        || fl.t_bits > fl.log_j
        || fl.p_bits > fl.log_j
        || fl.log_j != fl.t_bits + fl.p_bits + fl.w_bits_max
        || nt > 1 << fl.t_bits
    {
        return Err(ProveError::Unsupported);
    }
    if b4 {
        for t in 0..nt {
            fl.b4_geometry(t).ok_or(ProveError::Layout)?;
        }
    } else if k > 128 && !wide {
        return Err(ProveError::Unsupported);
    }
    let selectors = if s.has_link_protocol()
        || s.tables.iter().any(|t| !t.onehot_chunks.is_empty())
        || !s.shout_roms.is_empty()
        || !s.twist_memories.is_empty()
    {
        let l = spliff_verify::links::fold::Layout::with_arity(s, fl.n.clone(), statement, k)
            .ok_or(ProveError::Unsupported)?;
        if !l.windows.is_empty() {
            return Err(ProveError::Unsupported);
        }
        Some(l.chunks)
    } else {
        None
    };
    let mut tables = Vec::with_capacity(nt);
    let mut widths = Vec::with_capacity(nt);
    let mut gram: Option<Output<u64>> = None;
    let mut base = 0usize;
    let mut coordinates = 0usize;
    for (i, (t, stream)) in s.tables.iter().zip(streams).enumerate() {
        let n = usize::try_from(stream.total_rows()).map_err(|_| ProveError::Size)?;
        let width = t.num_wires as usize;
        let (wr, np) = (fl.w_rings[i], fl.p_cnt[i]);
        if width < 2
            || n == 0
            || n > u32::MAX as usize
            || n != fl.n[i]
            || n.div_ceil(k) != np
            || fl.has_partial[i] != (n % k != 0)
            || width.div_ceil(64) != wr
            || np > 1 << fl.p_bits
            || wr * 64 > 1 << fl.w_bits_max
            || fl.sb_cnt[i] != wr.div_ceil(spliff_prover::stage1::S1_BLOCK)
            || (!b4
                && fl.c_pack[i]
                    != (512 / wr.next_power_of_two())
                        .max(1)
                        .min(np.next_power_of_two()))
            || !t.check_schedule()
        {
            return Err(ProveError::Layout);
        }
        coordinates += width * np;
        if coordinates > i32::MAX as usize {
            return Err(ProveError::Unsupported);
        }
        let end = base
            .checked_add(t.public_ties as usize * n)
            .ok_or(ProveError::Layout)?;
        if end.div_ceil(8) > statement.len() {
            return Err(ProveError::Layout);
        }
        let packed = spliff_prover::stage1::packed_hints(t, *stream, n)
            .filter(|_| !b4 && t.constraints.iter().all(|row| row.is_linear()));
        let (w, g) = match packed {
            Some(rows) => wide_hints::trace(&d, rows, width, n, k)?,
            None if width > spliff_cpu::panel::MAX_WIDTH => return Err(ProveError::Unsupported),
            None => trace_table(&d, t, *stream, statement, base, n, k)?,
        };
        if let Some(all) = &selectors {
            // SAFETY: both trace paths waited for the command. Check the
            // verifier's complete selectors in shared memory, including
            // implicit Shout, Twist and Hotwire addresses.
            let words = unsafe { w.read(w.len()) };
            for c in &all[i] {
                let start = c.base_wire as usize;
                let end = start + (1 << c.log_width);
                for (r, row) in words.chunks_exact(2 * wr).enumerate() {
                    let mut count = 0;
                    for j in start / 32..end.div_ceil(32) {
                        let lo = start.saturating_sub(32 * j);
                        let hi = (end - 32 * j).min(32);
                        count += (row[j] & (!0u32 << lo) & (!0u32 >> (32 - hi))).count_ones();
                    }
                    if count != u32::from(r < n) {
                        return Err(ProveError::InvalidRow);
                    }
                }
            }
        }
        if let Some(total) = &mut gram {
            for (dst, &v) in total.data.iter_mut().zip(&g.data) {
                *dst += v;
            }
        } else {
            gram = Some(g);
        }
        widths.push(width);
        tables.push(w);
        base = end;
    }
    Ok(Box::new(State {
        d,
        fl,
        tables,
        gram: gram.ok_or(ProveError::Layout)?,
        widths,
        pcs: None,
        w0: Default::default(),
        projection_only: false,
        b4,
    }))
}

fn trace_table(
    d: &Job<'_>,
    t: &spliff_core::TableSpec,
    stream: &dyn TableInputStream,
    statement: &[u8],
    base: usize,
    n: usize,
    k: usize,
) -> Proof<(Buffer, Output<u64>)> {
    let width = t.num_wires as usize;
    let wr = width.div_ceil(64);
    let np = n.div_ceil(k);
    let ties = t.public_ties as usize;
    let mut cone = Cone::new(t).map_err(|_| ProveError::Unsupported)?;
    if n % k != 0 {
        // A common permutation of the physical, active-minus-physical
        // and virtual coordinates preserves every Gram dot product.
        cone.rows.extend((0..t.num_wires).map(|i| [XOR | 1, i]));
    }
    let vc = cone.rows.len();
    let cols = k * np;
    let stride = 2 * wr;
    let vs = vc.div_ceil(128) * 4;
    let size = input_words(t, n);
    if vc > u32::MAX as usize / np || vs * cols > 1 << 27 || size > 1 << 27 {
        return Err(ProveError::Unsupported);
    }
    let _pool = Pool::new();
    let trace = TracePlan::new(d, t);
    let mut packed = d.buffer(size);
    let public = fill_inputs(&mut packed, t, stream, 0, n);
    // check_schedule forbids overwriting public wires.
    check_public(public, ties, statement, base)?;
    let fused = trace.writes_cone(width, vc);
    let desc = if fused {
        d.buffer(0)
    } else {
        d.upload(&cone.encode())
    };
    let w = d.buffer(cols * stride);
    let v = d.buffer(cols * vs);
    let planes = trace.scratch(d, t, n);
    let bad = d.upload(&[0]);
    let mut dims = [
        width as u32,
        t.public_ties,
        trace.program.len() as u32,
        n as u32,
        1,
        stride as u32,
        cols as u32,
        vc as u32,
        vs as u32,
        0,
        0,
        trace.kind,
        0,
        k as u32,
        d.skip_zeros as u32,
    ];
    let shape = d.upload(&dims);
    dims[11] = STANDALONE;
    let pack = d.upload(&dims);
    dims[6] = k as u32;
    dims[8] = (vs * np) as u32;
    let global = d.upload(&dims);
    // SAFETY: the trace emits exactly cols padded rows, the transposed
    // cone has k columns of np*vs words. Counts fit u32 by the vc bound.
    let gram = unsafe {
        output(d, k * (k + 1) / 2, "gram", |gram, pool| {
            let mut cmd = d.commands(pool);
            trace.encode(
                &mut cmd,
                [&shape, &packed, &planes, &w],
                [n, cols, stride],
                Some((&v, &bad)),
            );
            if !fused {
                cmd.dispatch(
                    Kernel::pack_cone,
                    &[&pack, &w, &desc, &v, &bad],
                    [cone_groups(width, 1, vs), cols, 1],
                );
            }
            let trace = std::env::var_os("SPLIFF_METAL_TIMINGS")
                .map(|_| std::mem::replace(&mut cmd, d.commands(pool)).commit());
            cmd.dispatch(
                Kernel::gram_popcount_simd,
                &[&global, &v, gram],
                [k.div_ceil(4), k.div_ceil(4), 1],
            );
            let gram = cmd.commit();
            if let Some(trace) = trace {
                eprintln!("metal standalone_trace gpu_ms={:.6}", trace.wait());
            }
            gram.wait()
        })
    };
    // SAFETY: the command has completed.
    if unsafe { bad.read(1) }[0] != 0 {
        return Err(ProveError::InvalidRow);
    }
    Ok((w, gram))
}

impl ResidentFold for State<'_> {
    fn supports_b4_w0(&self) -> bool {
        self.b4 && self.d.skip_zeros
    }

    fn retain_b4_yg(&mut self) {
        if self.supports_b4_w0() {
            self.w0.select_yg(&self.d, self.fl);
        }
    }

    fn retain_w0(&mut self, source: W0Source) {
        self.projection_only = !self.b4 && matches!(source, W0Source::Z);
        self.w0.select(&self.d, self.fl, source);
    }

    fn finish_w0<'a>(self: Box<Self>) -> Option<Box<dyn W0Contraction + 'a>>
    where
        Self: 'a,
    {
        self.w0.detach(self.d)
    }

    fn b4_images(&mut self) -> Proof<Vec<u32>> {
        self.b4_table_images(0)
    }
    fn b4_table_images(&mut self, table: usize) -> Proof<Vec<u32>> {
        if !self.b4 {
            return Err(ProveError::Unsupported);
        }
        let w = self.tables.get(table).ok_or(ProveError::Layout)?;
        images(&self.d, self.fl, table, w)
    }
    fn images(&mut self, key: &[Ring60]) -> Proof<Vec<Vec<Ring60>>> {
        if self.b4 {
            return Err(ProveError::Unsupported);
        }
        pm60::columns(&self.d, self.fl, &self.tables, key)
    }
    fn tree_batch(
        &mut self,
        key: Option<&[[u64; 128]]>,
        digits: &[[i16; 64]],
    ) -> Proof<Vec<[[u64; 128]; spliff_prover::stage1::S1_RANK]>> {
        let projection_only = std::mem::take(&mut self.projection_only);
        if let Some((buffer, first)) = self.w0.stripe(key.is_some(), digits)? {
            return pm60::tree_buffer(
                &self.d,
                &mut self.pcs,
                key,
                buffer,
                first,
                digits.len() / spliff_verify::pcs::PCS_BLOCK,
            );
        }
        // PM60's Z pass only exists for retention. Decline it at the
        // first batch if this proof cannot keep the signed source.
        if projection_only {
            return Err(ProveError::Unsupported);
        }
        pm60::tree(&self.d, &mut self.pcs, key, digits)
    }
    fn link_words(&mut self, t: usize, indices: &[u32]) -> Proof<Vec<u64>> {
        let w = self.tables.get(t).ok_or(ProveError::Layout)?;
        let wr = self.fl.w_rings[t];
        if indices.len() > wr || indices.iter().any(|&j| j as usize >= wr) {
            return Err(ProveError::Layout);
        }
        // SAFETY: the trace has completed and W is immutable through fold.
        let words = unsafe { w.read(w.len()) };
        let mut out = Vec::with_capacity(self.fl.k * self.fl.p_cnt[t] * indices.len());
        for row in words.chunks_exact(2 * wr) {
            for &j in indices {
                let i = 2 * j as usize;
                out.push(u64::from(row[i]) | (u64::from(row[i + 1]) << 32));
            }
        }
        Ok(out)
    }
    fn project(&mut self, j: &TensorBin1) -> Proof<(Vec<i32>, Vec<u64>)> {
        let fl = self.fl;
        // A projection consumes the resident Gram exactly once.
        if self.gram.data.is_empty()
            || TensorBin1::dimensions(fl.log_j) != Some((j.l1, j.l2, j.l3))
            || j.s1.len() != BIN1_R << j.l1
            || j.s2.len() != BIN1_R << j.l2
            || j.b3.len() != BIN1_R << j.l3
            || j.s1
                .iter()
                .chain(&j.s2)
                .chain(&j.b3)
                .any(|&x| !(-1..=1).contains(&x))
        {
            return Err(ProveError::Layout);
        }
        let _pool = Pool::new();
        let d = &self.d;
        // Fuse only the trailing axes needed to form complete 32-bit masks.
        // The outer sign stays factored whenever one inner slice fills a word.
        let l1 = if j.l2 + j.l3 < 5 { 0 } else { j.l1 };
        let l2 = if j.l3 < 5 { 0 } else { j.l2 };
        let l3 = fl.log_j - l1 - l2;
        let signs = |s: &[i8], bits: usize| {
            if bits == 0 {
                d.upload(&vec![1; BIN1_R])
            } else {
                d.upload(&s.iter().map(|&v| v as u32).collect::<Vec<_>>())
            }
        };
        let a = signs(&j.s1, l1);
        let b = signs(&j.s2, l2);
        let mut masks = vec![[0u32; 2]; BIN1_R << (l3 - 5)];
        for (i, m) in masks.iter_mut().enumerate() {
            let r = i >> (l3 - 5);
            for bit in 0..32 {
                let x = i * 32 + bit;
                let mut s = j.b3[(r << j.l3) | (x % (1 << j.l3))];
                if l2 == 0 {
                    s *= j.s2[(r << j.l2) | ((x >> j.l3) % (1 << j.l2))];
                }
                if l1 == 0 {
                    s *= j.s1[x >> (j.l2 + j.l3)];
                }
                m[0] |= u32::from(s > 0) << bit;
                m[1] |= u32::from(s < 0) << bit;
            }
        }
        let masks = d.upload(masks.as_flattened());
        let mut y = Output {
            data: vec![0i32; fl.k * BIN1_R],
            needs_scrub: d.needs_scrub,
        };
        for (t, w) in self.tables.iter().enumerate() {
            let dims = d.upload(&[
                fl.k as u32,
                2 * fl.w_rings[t] as u32,
                fl.p_cnt[t] as u32,
                1 << (fl.w_bits_max - 5),
                l1 as u32,
                l2 as u32,
                (l3 - 5) as u32,
                (fl.j_base(t, 0) >> 5) as u32,
            ]);
            // SAFETY: validated dimensions bound the three tensor indices.
            let partial: Output<i32> = unsafe {
                output(d, fl.k * BIN1_R, "bin1", |out, pool| {
                    let mut cmd = d.commands(pool);
                    cmd.dispatch(
                        Kernel::standalone_project,
                        &[&dims, w, &a, &b, &masks, out],
                        [fl.k.div_ceil(4), BIN1_R, 1],
                    );
                    cmd.commit().wait()
                })
            };
            for (dst, &v) in y.data.iter_mut().zip(&partial.data) {
                *dst += v;
            }
        }
        Ok((y.take(), self.gram.take()))
    }
    fn fold(&mut self, alpha: &[FoldRow]) -> Proof<Vec<Vec<FoldRow>>> {
        let fl = self.fl;
        if alpha.len() != fl.k
            || alpha
                .as_flattened()
                .iter()
                .any(|x| !(-127..=127).contains(x))
        {
            return Err(ProveError::Layout);
        }
        let _pool = Pool::new();
        let d = &self.d;
        let mut bits = vec![0u32; fl.k.div_ceil(32) * FOLD_TAU * 8];
        for (i, row) in alpha.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                for b in 0..8 {
                    bits[(i / 32 * FOLD_TAU + j) * 8 + b] |= ((x as u32 >> b) & 1) << (i % 32);
                }
            }
        }
        let masks = d.upload(&bits);
        let mut folded = Vec::with_capacity(self.tables.len());
        for (t, w) in self.tables.iter().enumerate() {
            let width = self.widths[t];
            let dims = d.upload(&[
                fl.k as u32,
                2 * fl.w_rings[t] as u32,
                width as u32,
                d.skip_zeros as u32,
            ]);
            let bad = d.upload(&[0]);
            // SAFETY: each SIMD group writes at most 32 disjoint 18-short
            // rows. The kernel checks i32 sums before narrowing to i16.
            let mut z = unsafe {
                output(d, width * fl.p_cnt[t], "fold_int8", |out, pool| {
                    let mut cmd = d.commands(pool);
                    cmd.dispatch(
                        Kernel::standalone_fold,
                        &[&dims, w, &masks, out, &bad],
                        [width.div_ceil(32), fl.p_cnt[t], 1],
                    );
                    cmd.commit().wait()
                })
            };
            // SAFETY: all writes completed before returning the shared Vec.
            if unsafe { bad.read(1) }[0] != 0 {
                return Err(ProveError::InvalidRow);
            }
            folded.push(z.take());
        }
        Ok(folded)
    }
}

#[cfg(test)]
#[test]
fn public_words_ignore_padding_and_cross_byte_boundaries() {
    let words = [0x01234567, !0, 0x89abcdef, !3, 0x13579bdf, !4];
    let mut statement = [0u8; 14];
    for i in 0..3 * 37 {
        let bit = (words[2 * (i / 37) + i % 37 / 32] >> (i % 37 % 32)) & 1;
        statement[i / 8] |= (bit as u8) << (i % 8);
    }
    check_public(&words, 37, &statement, 0).unwrap();
    statement[13] ^= 1 << 6;
    assert!(matches!(
        check_public(&words, 37, &statement, 0),
        Err(ProveError::InvalidRow)
    ));
}

#[cfg(test)]
pub(super) fn bind_public_rows(stmt: &mut Vec<u8>, s: &SrelBundle, counts: &[usize]) {
    stmt.extend(b"SPLIFF-APP\x01");
    stmt.extend((s.name.len() as u32).to_le_bytes());
    stmt.extend(s.name.as_bytes());
    stmt.extend(0u64.to_le_bytes());
    for &n in counts {
        stmt.extend((n as u64).to_le_bytes());
    }
}

#[cfg(test)]
#[test]
fn standalone_shared_rounds() {
    use crate::MetalAmxEngine;
    use spliff_core::{srel::SparseRow, BitSliceOp::*, PrivacyMode, TableSpec, Transcript};
    use spliff_prover::FusedTableEngine;
    use spliff_verify::b4_folded::layout;
    struct Rows(usize);
    impl TableInputStream for Rows {
        fn total_rows(&self) -> u64 {
            self.0 as u64
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            for i in 0..n {
                let x = (i + start as usize) as u32;
                p[i] = x & 1;
                h[i / 32] |= (x >> 1 & 1) << (i % 32);
            }
        }
    }
    let engine = MetalAmxEngine::try_new().unwrap();
    for (n, width, mode) in [
        (1025usize, 69usize, PrivacyMode::ZkConstantTime),
        (32, 16385, PrivacyMode::ZkConstantTime),
        (128, 69, PrivacyMode::ZkStructuralZeroSkip),
        (2049, 69, PrivacyMode::ZkStructuralZeroSkip),
    ] {
        let spec = TableSpec {
            name: "shared".into(),
            num_wires: width as u32,
            public_ties: 1,
            num_hints: 1,
            onehot_chunks: vec![],
            constraints: vec![SparseRow::product(vec![(68, 1)], 2, 66)],
            forward_schedule: vec![
                Hint {
                    dst: 66,
                    hint_idx: 0,
                },
                And {
                    dst: 68,
                    a: 2,
                    b: 66,
                },
            ],
        };
        let s = SrelBundle {
            name: "shared".into(),
            tables: vec![spec],
            hotwire: None,
            shout_roms: vec![],
            twist_memories: vec![],
        };
        let mut stmt = vec![0u8; n.div_ceil(8)];
        for r in 0..n {
            stmt[r / 8] |= ((r & 1) as u8) << (r % 8);
        }
        bind_public_rows(&mut stmt, &s, &[n]);
        let (l, shape) = layout(&s, n, &stmt).unwrap();
        let fl = FoldedLayout::for_schedule(&s, &l, Some(&shape)).unwrap();
        assert_eq!(fl.z_digits, 1);
        let rows = Rows(n);
        let mut state = engine
            .resident_b4_fold(&s, &fl, &[&rows], &stmt, mode)
            .unwrap();
        let k = fl.k;
        let wr = fl.w_rings[0];
        let np = fl.p_cnt[0];
        let mut words = vec![0u64; np * k * wr];
        let bits = |i: usize| [1, i & 1, i >> 1 & 1, usize::from(i % 4 == 3)];
        for i in 0..n {
            for (w, b) in [1, 2, 66, 68].into_iter().zip(bits(i)) {
                words[i * wr + w / 64] |= (b as u64) << (w % 64);
            }
        }
        let cm = state.b4_images().unwrap();
        assert!(cm == engine.packed_b4(&fl, &words, mode).unwrap());
        let cols: Vec<_> = (0..4)
            .map(|a| {
                let mut col = vec![0; shape.stride() * shape.pack];
                for p in 0..np {
                    if p * k + a < n {
                        for (w, b) in [1, 2, 66, 68].into_iter().zip(bits(p * k + a)) {
                            col[p * shape.stride() + w] = b as u8;
                        }
                    }
                }
                col
            })
            .collect();
        let expected = spliff_cpu::CpuEngine::new()
            .commit_binary(&cols, &[], mode)
            .unwrap();
        assert!(cm[..expected.len()] == expected);
        let mut j = TensorBin1::new(&mut Transcript::new(&[7; 32], &[9; 32]), fl.log_j).unwrap();
        let saved = std::mem::replace(&mut j.s1[0], i8::MIN);
        assert!(matches!(state.project(&j), Err(ProveError::Layout)));
        j.s1[0] = saved;
        let (y, g) = state.project(&j).unwrap();
        assert!(matches!(state.project(&j), Err(ProveError::Layout)));
        for a in [0, 1, 2, 3, k - 1] {
            for r in 0..BIN1_R {
                let mut sum = 0;
                for p in 0..np {
                    if p * k + a >= n {
                        continue;
                    }
                    for (w, b) in [1, 2, 66, 68].into_iter().zip(bits(p * k + a)) {
                        let index = (r << fl.log_j) + fl.j_base(0, p) as usize + w;
                        sum += b as i32
                            * i32::from(
                                j.s1[index >> (j.l2 + j.l3)]
                                    * j.s2[(r << j.l2) + (index >> j.l3) % (1 << j.l2)]
                                    * j.b3[(r << j.l3) + index % (1 << j.l3)],
                            );
                    }
                }
                assert_eq!(y[a * BIN1_R + r], sum);
            }
            for b in 0..=a {
                let mut want = 0;
                for p in 0..np {
                    if p * k + a >= n {
                        continue;
                    }
                    let x = bits(p * k + a);
                    let z = bits(p * k + b);
                    want += x[3] * z[3] + (x[1] ^ x[2]) * (z[1] ^ z[2]);
                    if n % k != 0 {
                        want += width - x.into_iter().zip(z).filter(|(i, j)| i != j).count();
                    } else {
                        want += x.into_iter().zip(z).map(|(i, j)| i * j).sum::<usize>();
                    }
                }
                assert_eq!(g[a * (a + 1) / 2 + b], want as u64);
            }
        }
        let alpha: Vec<FoldRow> = (0..k)
            .map(|a| std::array::from_fn(|t| ((a * 11 + t * 17) % 43) as i16 - 21))
            .collect();
        let z = state.fold(&alpha).unwrap();
        for p in 0..np {
            for (index, w) in [1, 2, 66, 68].into_iter().enumerate() {
                let expected: FoldRow = std::array::from_fn(|t| {
                    (0..k.min(n - p * k))
                        .map(|a| bits(p * k + a)[index] as i16 * alpha[a][t])
                        .sum()
                });
                assert_eq!(z[0][p * width + w], expected);
            }
        }
        if k == 128 {
            let extreme = std::array::from_fn(|t| if t % 2 == 0 { 127 } else { -127 });
            let z = state.fold(&vec![extreme; k]).unwrap();
            assert_eq!(z[0][1], extreme.map(|x| x * 128));
        } else if k == 1024 {
            assert!(state.fold(&vec![[127; FOLD_TAU]; k]).is_err());
        }
        stmt[0] ^= 1;
        assert!(matches!(
            engine.resident_b4_fold(&s, &fl, &[&rows], &stmt, mode),
            Err(ProveError::InvalidRow)
        ));
    }
}

#[test]
fn linked_pm60_tables_cross_key_and_public_word_boundaries() {
    use spliff_core::{BitSliceOp::Not, OneHotChunkSpec, PrivacyMode, TableSpec, Transcript};
    use spliff_prover::{
        stage1::{S1_BLOCK, S1_RANK},
        FusedTableEngine,
    };
    use spliff_verify::links::fold::Layout;

    struct Ones(u64);
    impl TableInputStream for Ones {
        fn total_rows(&self) -> u64 {
            self.0
        }
        fn fill_batch(&self, _: u64, n: usize, public: &mut [u32], _: &mut [u32]) {
            public[..n].fill(1);
        }
    }
    let wide = (64 * S1_BLOCK) as u32;
    let table = |last| TableSpec {
        name: format!("table_{last}"),
        num_wires: last + 1,
        public_ties: 1,
        num_hints: 0,
        onehot_chunks: vec![OneHotChunkSpec {
            base_wire: 2,
            log_width: 1,
        }],
        constraints: vec![],
        forward_schedule: vec![Not { dst: 3, a: 2 }, Not { dst: last, a: 0 }],
    };
    let mut s = SrelBundle {
        name: "multi".into(),
        tables: vec![table(wide), table(64)],
        hotwire: None,
        shout_roms: vec![],
        twist_memories: vec![],
    };
    let mut stmt = vec![255; 13];
    stmt[12] = 1;
    bind_public_rows(&mut stmt, &s, &[33, 64]);
    let layout = Layout::for_folded(&s, vec![33, 64], &stmt, false).unwrap();
    let fl = FoldedLayout::new(&s, &layout).unwrap();
    let engine = crate::MetalAmxEngine::try_new().unwrap();
    let streams: [&dyn TableInputStream; 2] = [&Ones(33), &Ones(64)];
    let mode = PrivacyMode::default();
    let mut state = engine
        .resident_fold(&s, &fl, &streams, &stmt, mode)
        .unwrap();
    assert_eq!(state.link_words(0, &[512]).unwrap()[32..34], [1, 0]);
    assert_eq!(state.link_words(1, &[1, 0]).unwrap()[..2], [1, 6]);
    let mut key = vec![[0; 64]; S1_RANK * S1_BLOCK];
    key[0][0] = 1;
    let images = state.images(&key).unwrap();
    assert_eq!(images[0][S1_RANK * fl.k][0], 1);
    assert_eq!(images[0][S1_RANK * fl.k + 33][0], 0);
    let j = TensorBin1::new(&mut Transcript::new(&[3; 32], &[4; 32]), fl.log_j).unwrap();
    let (y, g) = state.project(&j).unwrap();
    assert_eq!(g[0], u64::from(wide + 1) + 3);
    for (r, &v) in y[..BIN1_R].iter().enumerate() {
        let entry = |i| {
            let x = (r << fl.log_j) + i;
            i32::from(
                j.s1[x >> (j.l2 + j.l3)]
                    * j.s2[(r << j.l2) + (x >> j.l3) % (1 << j.l2)]
                    * j.b3[(r << j.l3) + x % (1 << j.l3)],
            )
        };
        let base = fl.j_base(1, 0) as usize;
        assert_eq!(
            v,
            entry(1)
                + entry(2)
                + entry(wide as usize)
                + entry(base + 1)
                + entry(base + 2)
                + entry(base + 64)
        );
    }
    let z = state.fold(&vec![[1; FOLD_TAU]; fl.k]).unwrap();
    assert_eq!(z[0][wide as usize], [33; FOLD_TAU]);
    assert_eq!(z[1][64], [64; FOLD_TAU]);
    drop(state);
    s.tables[1].forward_schedule[0] = Not { dst: 3, a: 0 };
    assert!(matches!(
        engine.resident_fold(&s, &fl, &streams, &stmt, mode),
        Err(ProveError::InvalidRow)
    ));
}
