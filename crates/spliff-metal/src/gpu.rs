use crate::{
    plan,
    runtime::{Buffer, Commands, Job, Kernel, Pending, Pool},
    CompactHash, MetalAmxEngine,
};
use rayon::prelude::*;
use spliff_core::{
    b4::{simd_twiddles, OneHotPlan, ROOTS},
    B4Ring, PrivacyMode, TableSpec, B4_RANK,
};
use spliff_cpu::{
    b4::{check_selectors, SLOTS},
    panel::{Panel, Products, Reduction, Session, PROJECTIONS},
};
use spliff_prover::{FoldedTableState, FusedTableEngine, TableInputStream};
use std::time::Instant;

// K is a transcript parameter. Only the physical grid grows.
const MAX_PANELS: usize = 8;
const WIDE_COLS: usize = 1024;
const STRIPE_RINGS: usize = 16;
// Low bits give the first wire of an uninterrupted suffix of hints.
const DIRECT_HINTS: u32 = 1 << 31;

fn hint_suffix(t: &TableSpec) -> Option<u32> {
    let first = t.num_wires.checked_sub(t.num_hints)?;
    if t.public_ties != 0
        || t.num_wires % 256 != 0
        || !(2..DIRECT_HINTS).contains(&first)
        || t.num_hints == 0
        || t.forward_schedule.len() != t.num_hints as usize
    {
        return None;
    }
    t.forward_schedule
        .iter()
        .enumerate()
        .all(|(i, op)| {
            matches!(*op, spliff_core::BitSliceOp::Hint { dst, hint_idx }
            if hint_idx == i as u32 && dst == first + hint_idx)
        })
        .then_some(first)
}

#[derive(Clone, Copy)]
struct Grid {
    rows: usize,
    cols: usize,
    panels: usize,
}
impl Grid {
    fn new(panels: &[Panel]) -> Self {
        Self {
            rows: panels.iter().map(|p| p.rows).sum(),
            cols: panels.iter().map(|p| p.cols).sum(),
            panels: panels.len(),
        }
    }
}

pub(super) fn input_words(t: &TableSpec, rows: usize) -> usize {
    rows * t.public_ties.div_ceil(32) as usize + rows.div_ceil(32) * t.num_hints as usize
}

/// Keep the stream's native layout in shared memory. The returned prefix
/// contains just the row-major public words for statement validation.
pub(super) fn fill_inputs<'a>(
    inputs: &'a mut Buffer,
    t: &TableSpec,
    stream: &dyn TableInputStream,
    start: u64,
    rows: usize,
) -> &'a [u32] {
    let (public, hints) = inputs
        .cleared(input_words(t, rows))
        .split_at_mut(rows * t.public_ties.div_ceil(32) as usize);
    stream.fill_batch(start, rows, public, hints);
    public
}

// A common permutation of cone coordinates leaves every Gram entry
// unchanged. Copy 32 full physical words per SIMD group, then evaluate
// the last partial word and the virtual suffix one word per group.
pub(super) fn cone_groups(width: usize, pack: usize, vs: usize) -> usize {
    let full = width * pack / 32;
    full.div_ceil(32) + (vs - full)
}

pub(super) struct TracePlan {
    pub kind: u32,
    pub program: Buffer,
    aligned_words: usize,
}

impl TracePlan {
    pub fn new(d: &Job<'_>, t: &TableSpec) -> Self {
        let kind = hint_suffix(t).map_or_else(|| plan::compiled(t), |first| DIRECT_HINTS | first);
        let program = if kind == 0 {
            d.upload(&plan::windows(t))
        } else {
            d.buffer(0)
        };
        // Both B4 and standalone strides then contain only full rows.
        let aligned_words = if t.num_wires % 256 == 0 {
            t.num_wires as usize / 32
        } else {
            0
        };
        Self {
            kind,
            program,
            aligned_words,
        }
    }

    // The compiled writers produce the complete virtual suffix in
    // whole words. A partial standalone panel has extra complement
    // coordinates, so retain the general evaluator for that case.
    pub fn writes_cone(&self, width: usize, vc: usize) -> bool {
        match self.kind {
            2 => vc == width + (if width == 20562 { 544 } else { 416 }) * 32,
            3 => vc == width + (if width == 16090 { 228 } else { 216 }) * 32,
            4 => vc == width + (if width == 103047 { 1710 } else { 1720 }) * 32,
            _ => false,
        }
    }

    pub fn scratch(&self, d: &Job<'_>, t: &TableSpec, rows: usize) -> Buffer {
        d.buffer(if self.kind & DIRECT_HINTS != 0 {
            0
        } else if self.kind == 0 {
            rows.div_ceil(32) * t.num_wires as usize
        } else {
            rows * (t.num_hints as usize / 32)
        })
    }

    // SAFETY: shape describes the same grid and pitch as the four buffers.
    // The serial encoder orders the producer before its consumer.
    pub unsafe fn encode<'a>(
        &'a self,
        cmd: &mut Commands<'a>,
        [shape, inputs, scratch, w]: [&'a Buffer; 4],
        [rows, cols, stride]: [usize; 3],
        cone: Option<(&'a Buffer, &'a Buffer)>,
    ) {
        if self.kind == 0 || self.kind & DIRECT_HINTS != 0 {
            let planes = if self.kind == 0 {
                cmd.dispatch(
                    Kernel::bitslice_trace_32,
                    &[shape, &self.program, inputs, scratch],
                    [rows.div_ceil(32), 1, 1],
                );
                scratch
            } else {
                inputs
            };
            let grid = if self.aligned_words > 0 {
                let padded_rows = cols * (stride / self.aligned_words);
                [self.aligned_words, padded_rows.div_ceil(32), 1]
            } else {
                [stride, cols, 1]
            };
            cmd.dispatch(Kernel::pack_columns, &[shape, planes, w], grid);
        } else {
            cmd.dispatch(
                Kernel::unpack_hints,
                &[shape, inputs, scratch],
                [if self.kind == 4 { 50 } else { 24 }, rows.div_ceil(32), 1],
            );
            // Trace-only calls set vs=0. No cone or error buffer is touched.
            let (v, bad) = cone.unwrap_or((&self.program, &self.program));
            if self.kind == 4 {
                debug_assert_eq!(rows, cols);
                cmd.dispatch(
                    Kernel::keccak_table,
                    &[shape, inputs, w, scratch, v, bad],
                    [rows, 1, 1],
                );
                return;
            }
            cmd.dispatch(
                Kernel::compiled_table,
                &[shape, inputs, w, scratch, v],
                [cols.div_ceil(32), 1, 1],
            );
        }
    }
}

// Budget 16 MiB per input, cone or selector array, unless one panel is larger.
fn batch_limit(largest: usize) -> usize {
    (4 * 1024 * 1024 / largest.max(1)).clamp(1, MAX_PANELS)
}

fn max_cols(s: &Session, panels: usize) -> usize {
    s.rows
        .div_ceil(s.pack as u64)
        .min((s.capacity * panels) as u64) as usize
}

// More columns already supply independent groups. Recycle the same
// partial-sum budget instead of multiplying it by the batch length.
fn splits(rings: usize, panels: usize) -> usize {
    rings.div_ceil(32).min(MAX_PANELS.div_ceil(panels).max(2))
}

// Native writers fill W without a forward schedule. The empty descriptor
// supplies geometry only and cannot establish that any wire is zero.
fn dense_rings(s: &Session, direct: bool, hot: &OneHotPlan) -> Vec<u32> {
    if direct {
        return (0..(s.stride / 8) as u32).collect();
    }
    let mut rings = s.panel(0).active;
    if !hot.mask.is_empty() {
        rings.retain(|&r| {
            hot.mask[r as usize * 8..][..8]
                .iter()
                .any(|&x| x != u32::MAX)
        });
    }
    rings
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Table(&'a dyn TableInputStream),
    Direct(CompactHash, &'a [u32]),
}

struct Static {
    fused_cone: bool,
    gram_from_w: bool,
    rings: Vec<u32>,
    active: Buffer,
    max_splits: usize,
    j: Buffer,
    bias: Buffer,
    trace: Option<TracePlan>,
    nchunks: usize,
    chunks: Buffer,
    mask: Buffer,
    powers: Buffer,
    indices: Buffer,
    tw: Buffer,
    key: Buffer,
    // Reused between serial compute commands on this queue.
    partial: Buffer,
    stripe: Buffer,
    starts: Vec<Buffer>,
}

#[derive(Clone, Copy)]
enum Binding {
    Standalone,
    Composite,
}

struct Slot {
    bin1: Buffer,
    splits: usize,
    z: Buffer,
    selectors: Buffer,
    direct: bool,
    check: Buffer,
    shape: Buffer,
    inputs: Buffer,
    planes: Buffer,
    w: Buffer,
    v: Buffer,
    cm: Buffer,
    gram: Buffer,
}
impl Slot {
    fn new(
        d: &Job<'_>,
        s: &Session,
        a: &Static,
        direct: Option<CompactHash>,
        panels: usize,
    ) -> Self {
        let cols = max_cols(s, panels);
        let rows = s.rows.min((cols * s.pack) as u64) as usize;
        let in_words = direct.map_or(input_words(s.spec, rows), |hash| rows * hash.input_words());
        assert!(in_words <= u32::MAX as usize && cols * s.vstride <= u32::MAX as usize);
        Self {
            bin1: d.buffer(PROJECTIONS * cols),
            z: d.buffer(panels * s.stride * 32),
            shape: d.buffer(15),
            direct: direct.is_some(),
            selectors: d.buffer((a.nchunks * cols).div_ceil(2)),
            splits: 0,
            check: d.buffer(50),
            inputs: d.buffer(in_words),
            planes: a
                .trace
                .as_ref()
                .map_or_else(|| d.buffer(0), |t| t.scratch(d, s.spec, rows)),
            w: d.buffer(cols * s.stride),
            v: d.buffer(if a.gram_from_w { 0 } else { cols * s.vstride }),
            cm: d.buffer(cols * SLOTS * 2),
            gram: d.buffer(cols * s.capacity),
        }
    }
    fn setup(&mut self, s: &Session, grid: Grid, a: &Static, kind: u32) {
        let t = s.spec;
        let skip = s.privacy == PrivacyMode::ZkStructuralZeroSkip;
        let active = if skip && grid.rows < s.pack {
            let live = (grid.rows * t.num_wires as usize).div_ceil(256);
            a.rings.partition_point(|&r| (r as usize) < live)
        } else {
            a.rings.len()
        };
        self.splits = active.div_ceil(32).min(a.max_splits);
        self.shape.write(&[
            t.num_wires,
            t.public_ties,
            a.trace.as_ref().map_or(0, |t| t.program.len() as u32),
            grid.rows as u32,
            s.pack as u32,
            s.stride as u32,
            grid.cols as u32,
            s.cone.rows.len() as u32,
            s.vstride as u32,
            active as u32,
            self.splits as u32,
            kind,
            a.nchunks as u32,
            s.capacity as u32,
            skip as u32,
        ]);
        self.check.write(&[0]);
    }
    fn fill(&mut self, s: &Session, panels: &[Panel], a: &Static, source: Source<'_>) -> Grid {
        let grid = Grid::new(panels);
        let p = &panels[0];
        match source {
            Source::Table(stream) => {
                let trace = a.trace.as_ref().unwrap();
                self.setup(s, grid, a, trace.kind);
                fill_inputs(&mut self.inputs, s.spec, stream, p.start, grid.rows);
            }
            Source::Direct(hash, input) => {
                self.setup(s, grid, a, hash as u32);
                let width = hash.input_words();
                let offset = p.start as usize * width;
                self.inputs
                    .write(&input[offset..offset + grid.rows * width]);
            }
        }
        s.record_batch(grid.rows);
        grid
    }
    fn trace<'a>(
        &'a self,
        d: &'a Job<'_>,
        pool: &'a Pool,
        a: &'a Static,
        s: &Session,
        grid: Grid,
    ) -> Pending<'a> {
        let mut cmd = d.commands(pool);
        // SAFETY: validated schedule, panel-bounded buffers. The serial
        // compute encoder orders the producer before the transpose.
        unsafe {
            if self.direct {
                cmd.dispatch(
                    Kernel::compact_trace_metal,
                    &[&self.shape, &self.inputs, &self.w, &self.v, &self.check],
                    [grid.cols.div_ceil(32), 1, 1],
                );
                return cmd.commit();
            }
            a.trace.as_ref().unwrap().encode(
                &mut cmd,
                [&self.shape, &self.inputs, &self.planes, &self.w],
                [grid.rows, grid.cols, s.stride],
                Some((&self.v, &self.check)),
            );
        }
        cmd.commit()
    }
    fn submit<'a>(
        &'a self,
        d: &'a Job<'_>,
        pool: &'a Pool,
        a: &'a Static,
        s: &Session,
        grid: Grid,
        profile: bool,
    ) -> (Option<Pending<'a>>, Option<Pending<'a>>, Pending<'a>) {
        let mut cmd = d.commands(pool);
        let tiles = grid.cols.min(s.capacity).div_ceil(4);
        let splits = self.splits;
        // SAFETY: the queue orders these reads after trace and packing.
        unsafe {
            let pack_cone = !self.direct && !a.fused_cone && !a.gram_from_w;
            if pack_cone {
                cmd.dispatch(
                    Kernel::pack_cone,
                    &[&self.shape, &self.w, &a.indices, &self.v, &self.check],
                    [
                        cone_groups(s.spec.num_wires as usize, s.pack, s.vstride),
                        grid.cols,
                        1,
                    ],
                );
            }
            // Only split the serial encoder when collecting GPU timestamps.
            // Queue all the work before waiting, as in the normal path.
            let cone = (profile && pack_cone)
                .then(|| std::mem::replace(&mut cmd, d.commands(pool)).commit());
            if grid.cols == WIDE_COLS && !a.starts.is_empty() {
                self.encode_wide(&mut cmd, a);
            } else {
                encode_b4(
                    &mut cmd,
                    grid.cols,
                    splits,
                    a.nchunks,
                    [
                        &self.shape,
                        &self.w,
                        &a.active,
                        &a.tw,
                        &a.key,
                        &a.partial,
                        &a.mask,
                        &self.cm,
                        &a.chunks,
                        &self.selectors,
                        &a.powers,
                    ],
                );
            }
            let b4 = profile.then(|| std::mem::replace(&mut cmd, d.commands(pool)).commit());
            cmd.dispatch(
                Kernel::bin1_packed,
                &[&self.shape, &self.w, &a.j, &self.bin1, &a.bias],
                [grid.cols.div_ceil(8), PROJECTIONS / 4, 1],
            );
            let gram_input = if a.gram_from_w { &self.w } else { &self.v };
            cmd.dispatch(
                Kernel::gram_popcount_simd,
                &[&self.shape, gram_input, &self.gram],
                [tiles, tiles, grid.panels],
            );
            (cone, b4, cmd.commit())
        }
    }
    // SAFETY: full dense grid only. Each 16-ring stripe fits the
    // shared scratch. The same serial queue orders the two slots.
    unsafe fn encode_wide<'a>(&'a self, cmd: &mut crate::runtime::Commands<'a>, a: &'a Static) {
        for (i, start) in a.starts.iter().enumerate() {
            let count = STRIPE_RINGS.min(a.rings.len() - i * STRIPE_RINGS);
            cmd.dispatch(
                Kernel::b4_ntt_stripe,
                &[&self.shape, &self.w, &a.active, &a.tw, &a.stripe, start],
                [WIDE_COLS / 16, 2, count],
            );
            cmd.dispatch(
                Kernel::b4_rank_stripe,
                &[&self.shape, &a.stripe, &a.active, &a.key, &a.partial, start],
                [512, 1, 1],
            );
        }
        cmd.dispatch(
            Kernel::b4_finish_stripe,
            &[&a.partial, &self.cm],
            [32, B4_RANK * 16, 1],
        );
    }

    fn bind(
        &self,
        s: &Session,
        panels: Vec<Panel>,
        grid: Grid,
        trace_ms: f64,
        binding: Binding,
    ) -> Vec<(Panel, Products)> {
        // SAFETY: the caller waits for the whole product command before binding.
        if !self.direct {
            assert_eq!(
                unsafe { self.check.read(1) }[0],
                0,
                "non-Boolean affine row"
            );
        }
        // Device descriptors may split one selector across several rings.
        // Validate its original interval, including live vs padded rows.
        if !s.spec.onehot_chunks.is_empty() {
            let w = unsafe { self.w.read(grid.cols * s.stride) };
            check_selectors(s.spec, w, s.stride, s.pack, Some(grid.rows));
        }
        let images = unsafe { self.cm.read(grid.cols * SLOTS * 2) };
        let gram_words = panels.iter().map(|p| p.cols * p.cols).sum();
        let gram = unsafe { self.gram.read_signed(gram_words) };
        let bin1 = unsafe { self.bin1.read_signed(PROJECTIONS * grid.cols) };
        // Only the completed shared slices cross threads. Panel XOFs
        // are independent, and indexed collection restores their order.
        let bind = |(i, mut p): (usize, Panel)| {
            let base = i * s.capacity;
            let cm: Vec<_> = images[base * SLOTS * 2..(base + p.cols) * SLOTS * 2]
                .chunks_exact(512)
                .map(|ring| {
                    let mut c = B4Ring::default();
                    c.p1.copy_from_slice(&ring[..256]);
                    c.p2.copy_from_slice(&ring[256..]);
                    c
                })
                .collect();
            let offset = base * s.capacity;
            let gram = &gram[offset..offset + p.cols * p.cols];
            let bin1 = &bin1[base * PROJECTIONS..(base + p.cols) * PROJECTIONS];
            s.bind(&mut p, &cm, gram, bin1);
            // The trace timer covers the batch once.
            let trace_ms = if i == 0 { trace_ms } else { 0. };
            (
                p,
                Products {
                    cm,
                    trace_ms,
                    ..Products::default()
                },
            )
        };
        if panels.len() > 1 {
            if matches!(binding, Binding::Standalone) {
                panels.into_par_iter().enumerate().map(bind).collect()
            } else {
                // A composite lane runs on an OS thread whose caller may occupy
                // the only Rayon worker. Bind panels across a bounded OS thread scope.
                let threads = panels.len().min(4);
                let chunk = panels.len().div_ceil(threads);
                let bind_ref = &bind;
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(threads);
                    let mut iter = panels.into_iter().enumerate();
                    while iter.len() > 0 {
                        let part: Vec<_> = iter.by_ref().take(chunk).collect();
                        handles.push(
                            scope.spawn(move || part.into_iter().map(bind_ref).collect::<Vec<_>>()),
                        );
                    }
                    let mut out = Vec::with_capacity(grid.panels);
                    for h in handles {
                        out.extend(h.join().unwrap());
                    }
                    out
                })
            }
        } else {
            panels.into_iter().enumerate().map(bind).collect()
        }
    }

    fn fold<'a>(
        &'a self,
        d: &'a Job<'_>,
        pool: &'a Pool,
        s: &Session,
        batch: &[(Panel, Products)],
        alpha: &'a mut Buffer,
    ) -> Pending<'a> {
        let mut masks = [0u32; MAX_PANELS * 32];
        for ((p, _), dst) in batch.iter().zip(masks.chunks_exact_mut(32)) {
            for (i, &x) in p.alpha.iter().enumerate() {
                for j in 0..8 {
                    dst[(i / 32) * 8 + j] |= u32::from(((x as u8) >> j) & 1) << (i & 31);
                }
            }
        }
        alpha.write(&masks[..batch.len() * 32]);
        let mut cmd = d.commands(pool);
        // SAFETY: at most 128 columns per panel. Each panel writes its own Z.
        unsafe {
            cmd.dispatch(
                Kernel::fold_packed,
                &[&self.shape, &self.w, alpha, &self.z],
                [s.stride, batch.len(), 1],
            );
        }
        cmd.commit()
    }
}

// One slot per in-flight grid. Bind one grid while the GPU produces the next.
struct Pipeline<'a> {
    d: &'a Job<'a>,
    source: Source<'a>,
    plan: Static,
    slots: Vec<Slot>,
    alpha: Vec<Buffer>,
    limit: usize,
}
impl<'a> Pipeline<'a> {
    fn new(d: &'a Job<'_>, s: &Session, source: Source<'a>) -> Self {
        let direct = match source {
            Source::Direct(h, _) => Some(h),
            Source::Table(_) => None,
        };
        // Constant-time panels use the full dense ring list, including
        // rings entirely covered by one-hot chunks.
        let dense = OneHotPlan::default();
        let hot = match s.privacy {
            PrivacyMode::ZkConstantTime => &dense,
            PrivacyMode::ZkStructuralZeroSkip => &s.hot,
        };
        let largest = input_words(s.spec, s.capacity * s.pack)
            .max(s.capacity * s.vstride)
            .max((s.capacity * hot.chunks.len()).div_ceil(2));
        let limit = batch_limit(largest).min(s.count);
        let plan = Static::new(d, s, limit, direct.is_some(), hot);
        // Narrow dense tables can keep more grids in flight. Overlap
        // CPU packing and digest reduction with the serial Metal queue.
        // Bound input storage by the old two 16 MiB pages.
        let depth = if plan.gram_from_w
            && largest * limit <= 2 * 1024 * 1024
            && matches!(source, Source::Table(t) if t.dense_rows().is_some())
        {
            4
        } else {
            2
        };
        let n = s.count.div_ceil(limit).min(depth);
        Self {
            d,
            source,
            slots: (0..n)
                .map(|_| Slot::new(d, s, &plan, direct, limit))
                .collect(),
            alpha: (0..n).map(|_| d.buffer(limit * 32)).collect(),
            plan,
            limit,
        }
    }

    fn batch(
        &mut self,
        s: &Session,
        range: std::ops::Range<usize>,
        binding: Binding,
        mut output: Option<&mut [u32]>,
    ) -> Vec<(Panel, Products)> {
        assert!(range.len() <= self.slots.len() * self.limit);
        let pool = Pool::new();
        let profile = std::env::var_os("SPLIFF_METAL_TIMINGS").is_some();
        let mut pending = Vec::with_capacity(self.slots.len());
        let mut results = Vec::with_capacity(range.len());
        for (slot, first) in self.slots.iter_mut().zip(range.clone().step_by(self.limit)) {
            let panels: Vec<_> = (first..range.end.min(first + self.limit))
                .map(|i| s.panel(i))
                .collect();
            let grid = slot.fill(s, &panels, &self.plan, self.source);
            let trace = slot.trace(self.d, &pool, &self.plan, s, grid);
            let submitted = slot.submit(self.d, &pool, &self.plan, s, grid, profile);
            pending.push((&*slot, panels, grid, trace, submitted));
        }
        let mut folds = Vec::with_capacity(pending.len());
        for ((slot, panels, grid, trace, submitted), alpha) in
            pending.into_iter().zip(&mut self.alpha)
        {
            let trace_ms = trace.wait();
            let (cone, b4, gram_bin) = submitted;
            let cone_ms = cone.map_or(0., Pending::wait);
            let b4_ms = b4.map_or(0., Pending::wait);
            let gram_bin_ms = gram_bin.wait();
            let bind_start = profile.then(Instant::now);
            if let Some(out) = output.take() {
                // SAFETY: the direct trace of the first column wrote the check buffer.
                out.copy_from_slice(unsafe { slot.check.read(out.len()) });
            }
            let products = slot.bind(s, panels, grid, trace_ms, binding);
            if let Some(start) = bind_start {
                let bind_ms = start.elapsed().as_secs_f64() * 1000.;
                eprintln!("metal trace={trace_ms:.6} cone={cone_ms:.6} b4={b4_ms:.6} gram_bin={gram_bin_ms:.6} bind={bind_ms:.6}");
            }
            let fold = slot.fold(self.d, &pool, s, &products, alpha);
            folds.push((slot, products, fold));
        }
        for (slot, mut batch, fold) in folds {
            let fold_ms = fold.wait();
            let handoff = profile.then(Instant::now);
            // SAFETY: the fold wrote all 32 signed coordinates per word.
            let z = unsafe { slot.z.read_signed(batch.len() * s.stride * 32) };
            for ((_, products), row) in batch.iter_mut().zip(z.chunks_exact(s.stride * 32)) {
                products.z = row.to_vec();
            }
            results.extend(batch);
            if let Some(start) = handoff {
                eprintln!(
                    "metal fold={fold_ms:.6} handoff={:.6}",
                    start.elapsed().as_secs_f64() * 1000.
                );
            }
        }
        results
    }
}

impl MetalAmxEngine {
    pub(super) fn run(
        &self,
        idx: u16,
        spec: &TableSpec,
        stream: &dyn TableInputStream,
        seed: &[u8; 32],
        privacy: PrivacyMode,
    ) -> FoldedTableState {
        let start = Instant::now();
        let s = Session::new(spec, stream.total_rows(), seed, privacy);
        self.execute(idx, &s, Source::Table(stream), None, start)
    }

    fn execute(
        &self,
        idx: u16,
        s: &Session,
        source: Source<'_>,
        mut output: Option<&mut [u32]>,
        start: Instant,
    ) -> FoldedTableState {
        let _pool = Pool::new();
        let mut result = Reduction::new(s, idx, self.name());
        if s.count != 0 {
            let job = self.device.job(s.privacy);
            let mut pipeline = Pipeline::new(&job, s, source);
            let n = pipeline.slots.len() * pipeline.limit;
            let mut reduce = |batch: Vec<(Panel, Products)>| {
                for (p, products) in batch {
                    result.push_bound(s, &p, products.cm, products.z, products.trace_ms);
                }
            };
            if s.count <= n {
                reduce(pipeline.batch(s, 0..s.count, Binding::Standalone, output));
                return result.finish(s, start.elapsed().as_secs_f64() * 1e3);
            }
            // One ordered consumer overlaps the table digest and signed
            // image reduction with the next batch. No Metal objects leave
            // the producer thread. cpu+metal schedules separate CPU panels.
            std::thread::scope(|scope| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<(Panel, Products)>>(0);
                scope.spawn(move || rx.into_iter().for_each(reduce));
                for first in (0..s.count).step_by(n) {
                    tx.send(pipeline.batch(
                        s,
                        first..s.count.min(first + n),
                        Binding::Standalone,
                        output.take(),
                    ))
                    .unwrap();
                }
            });
        }
        result.finish(s, start.elapsed().as_secs_f64() * 1e3)
    }
}

impl Static {
    fn new(d: &Job<'_>, s: &Session, limit: usize, direct: bool, hot: &OneHotPlan) -> Self {
        let spec = s.spec;
        assert!(
            spec.forward_schedule.len() <= u32::MAX as usize / 10
                && s.cone.rows.len() <= u32::MAX as usize / s.pack
        );
        let trace = (!direct).then(|| TracePlan::new(d, spec));
        let fused_cone = trace
            .as_ref()
            .is_some_and(|t| t.writes_cone(spec.num_wires as usize, s.cone.rows.len()));
        // Aligned hint-only tables have no virtual coordinates when the
        // cone contains just physical wires. Gram can consume the packed
        // columns directly, avoiding a second full-size shared buffer.
        let gram_from_w = trace.as_ref().is_some_and(|t| t.kind & DIRECT_HINTS != 0)
            && s.cone.rows.len() == spec.num_wires as usize
            && s.stride == s.vstride;
        let (diff, neg, bias) = s.signed_j();
        let mut j = d.buffer(diff.len() + neg.len());
        j.write(diff);
        j.write_at(diff.len(), neg);
        let mut key = d.buffer(s.stride / 8 * SLOTS * 4);
        plan::prepared_key(&mut key, &s.plan.key[..s.stride / 8 * SLOTS * 2]);
        let rings = dense_rings(s, direct, hot);
        let wide = hot.chunks.is_empty()
            && s.capacity * limit == WIDE_COLS
            && s.rows.div_ceil(s.pack as u64) >= WIDE_COLS as u64;
        let starts = if wide {
            (0..rings.len())
                .step_by(STRIPE_RINGS)
                .map(|first| d.upload(&[first as u32]))
                .collect()
        } else {
            Vec::new()
        };
        let parts = splits(rings.len(), limit);
        Self {
            active: d.upload(&rings),
            max_splits: parts,
            rings,
            starts,
            partial: d.buffer(if parts > 1 || wide {
                parts * max_cols(s, limit) * SLOTS * 2
            } else {
                0
            }),
            stripe: d.buffer(if wide {
                STRIPE_RINGS * WIDE_COLS * 512
            } else {
                0
            }),
            j,
            bias: d.upload(&bias.iter().map(|&x| x as u32).collect::<Vec<_>>()),
            trace,
            nchunks: hot.chunks.len(),
            mask: d.upload(&hot.mask),
            powers: d.upload(&hot.powers),
            chunks: d.upload(hot.chunks.as_flattened()),
            fused_cone,
            gram_from_w,
            indices: if direct || fused_cone || gram_from_w {
                d.buffer(0)
            } else {
                d.upload(&s.cone.encode())
            },
            tw: d.upload(&simd_twiddles(ROOTS)),
            key,
        }
    }
}
impl spliff_cpu::composite::PanelWorker for MetalAmxEngine {
    fn shared_engine(&self) -> Option<&dyn FusedTableEngine> {
        Some(self)
    }
    fn label(&self) -> &'static str {
        self.name()
    }
    fn run(
        &self,
        s: &Session,
        stream: &dyn TableInputStream,
        lane: &mut spliff_cpu::composite::Lane<'_>,
    ) -> Result<(), String> {
        use spliff_cpu::composite::Batch;
        if s.count == 0 {
            return Ok(());
        }
        let _pool = Pool::new();
        let job = self.device.job(s.privacy);
        let mut pipeline = Pipeline::new(&job, s, Source::Table(stream));
        lane.process(pipeline.limit * pipeline.slots.len(), |indices| {
            let mut parts = pipeline
                .batch(s, indices, Binding::Composite, None)
                .into_iter()
                .map(|(p, products)| Batch::single(s, p, products));
            let mut batch = parts.next().expect("empty panel range");
            for part in parts {
                batch.append_with_privacy(part, s.privacy);
            }
            Ok(batch)
        })
    }
}

impl MetalAmxEngine {
    /// Native input words, with the same W, V and K=128 transcript as
    /// CUDA's direct producer. This API does not select a proof relation.
    pub fn compact_stage1(
        &self,
        hash: CompactHash,
        input: &[u32],
        seed: &[u8; 32],
    ) -> Result<FoldedTableState, String> {
        self.compact(hash, input, seed, None)
    }

    pub(super) fn compact(
        &self,
        hash: CompactHash,
        input: &[u32],
        seed: &[u8; 32],
        first_output: Option<&mut [u32]>,
    ) -> Result<FoldedTableState, String> {
        let start = Instant::now();
        let width = hash.input_words();
        if !input.len().is_multiple_of(width) {
            return Err("partial compact input".into());
        }
        let rows = (input.len() / width) as u64;
        if let Some(out) = &first_output {
            let available = match hash {
                CompactHash::Sha256 | CompactHash::Blake3 => 8,
                CompactHash::Simon128 => 4,
                CompactHash::Keccak => 50,
            };
            if rows == 0 || out.len() > available {
                return Err("invalid compact output length".into());
            }
        }
        let (wires, pairs) = hash.dimensions();
        let (pack, _) = spliff_core::b4::layout(wires).unwrap();
        if rows.div_ceil(pack as u64) > i32::MAX as u64 / 127 {
            return Err("table exceeds signed fold capacity".into());
        }
        // Only the common panel geometry, projections, transcript and
        // reduction need a Session. The native writer produces V directly.
        let layout = TableSpec {
            name: String::new(),
            num_wires: wires as u32,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: vec![],
            constraints: vec![],
            forward_schedule: vec![],
        };
        let mut s = Session::new(&layout, rows, seed, PrivacyMode::default());
        s.vstride = (pairs * s.pack).div_ceil(128) * 4;
        Ok(self.execute(0, &s, Source::Direct(hash, input), first_output, start))
    }
}

// A single partition writes the canonical image directly. A selector-only
// tile needs no partial buffer or initialization pass.
pub(super) unsafe fn encode_dense<'a>(
    cmd: &mut Commands<'a>,
    cols: usize,
    splits: usize,
    [shape, w, active, tw, key, partial, mask, cm]: [&'a Buffer; 8],
) {
    if splits == 0 {
        return;
    }
    let dst = if splits == 1 { cm } else { partial };
    cmd.dispatch(
        Kernel::b4_ntt_commit_1pass,
        &[shape, w, active, tw, key, dst, mask],
        [cols.div_ceil(16), 2, splits],
    );
    if splits > 1 {
        cmd.dispatch(
            Kernel::b4_reduce,
            &[shape, partial, cm],
            [cols * B4_RANK, 1, 1],
        );
    }
}

// SAFETY: callers size buffers for the same shape, public key and split count.
unsafe fn encode_b4<'a>(
    cmd: &mut crate::runtime::Commands<'a>,
    cols: usize,
    splits: usize,
    nchunks: usize,
    [shape, w, active, tw, key, partial, mask, cm, chunks, selectors, powers]: [&'a Buffer; 11],
) {
    assert!(splits != 0 || nchunks != 0);
    encode_dense(
        cmd,
        cols,
        splits,
        [shape, w, active, tw, key, partial, mask, cm],
    );
    if nchunks != 0 {
        cmd.dispatch(
            Kernel::hot_indices,
            &[shape, w, chunks, selectors],
            [cols.div_ceil(32), nchunks, 1],
        );
        cmd.dispatch(
            Kernel::hot_gather,
            &[shape, chunks, selectors, powers, key, cm],
            [SLOTS, cols.div_ceil(32), 1],
        );
    }
}

impl MetalAmxEngine {
    pub(super) fn render_rows(
        &self,
        spec: &TableSpec,
        input: &dyn TableInputStream,
        privacy: PrivacyMode,
        sink: &mut spliff_prover::stage1::TraceSink<'_>,
    ) -> Result<(), spliff_prover::ProveError> {
        use spliff_prover::ProveError;
        let width = spec.num_wires as usize;
        let (pack, capacity) = spliff_core::b4::layout(width).ok_or(ProveError::Unsupported)?;
        if !spec.check_schedule() {
            return Err(ProveError::Layout);
        }
        let total = usize::try_from(input.total_rows()).map_err(|_| ProveError::Size)?;
        if total == 0 {
            return Ok(());
        }
        // Trace-only callers need no cone, key, selector plan or panel products.
        let panel_rows = pack * capacity;
        let limit = batch_limit(input_words(spec, panel_rows));
        let max_rows = total.min(limit * panel_rows);
        let size = input_words(spec, max_rows);
        if size > u32::MAX as usize {
            return Err(ProveError::Unsupported);
        }
        let stride = (width * pack).div_ceil(256) * 8;
        let _pool = Pool::new();
        let d = &self.device.job(privacy);
        let plan = TracePlan::new(d, spec);
        let mut shape = d.buffer(15);
        let mut inputs = d.buffer(size);
        let scratch = plan.scratch(d, spec, max_rows);
        let w = d.buffer(max_rows.div_ceil(pack) * stride);
        for start in (0..total).step_by(max_rows) {
            let rows = max_rows.min(total - start);
            let cols = rows.div_ceil(pack);
            fill_inputs(&mut inputs, spec, input, start as u64, rows);
            shape.write(&[
                spec.num_wires,
                spec.public_ties,
                plan.program.len() as u32,
                rows as u32,
                pack as u32,
                stride as u32,
                cols as u32,
                0,
                0,
                0,
                0,
                plan.kind,
                0,
                capacity as u32,
                (privacy == PrivacyMode::ZkStructuralZeroSkip) as u32,
            ]);
            // Bound autoreleased encoders and command buffers to this grid.
            let pool = Pool::new();
            let mut cmd = d.commands(&pool);
            // SAFETY: rows <= max_rows, with identical strides for all grids.
            unsafe {
                plan.encode(
                    &mut cmd,
                    [&shape, &inputs, &scratch, &w],
                    [rows, cols, stride],
                    None,
                );
            }
            cmd.commit().wait();
            // SAFETY: trace completed, and each callback finishes before reuse.
            let words = unsafe { w.read(cols * stride) };
            for (i, panel) in words.chunks(capacity * stride).enumerate() {
                sink(panel_rows.min(rows - i * panel_rows), pack, panel)?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct BinaryTileScratch {
    shape: Option<Buffer>,
    w: Option<Buffer>,
    rings: Option<Buffer>,
    key: Option<Buffer>,
    partial: Option<Buffer>,
    mask: Option<Buffer>,
    cm: Option<Buffer>,
    chunks: Option<Buffer>,
    selectors: Option<Buffer>,
    powers: Option<Buffer>,
}

impl BinaryTileScratch {
    fn buffer<'a>(slot: &'a mut Option<Buffer>, d: &Job<'_>, words: usize) -> &'a mut Buffer {
        if slot.as_ref().is_none_or(|b| b.len() < words) {
            *slot = Some(d.buffer(words));
        }
        slot.as_mut().unwrap()
    }

    fn upload<'a>(slot: &'a mut Option<Buffer>, d: &Job<'_>, data: &[u32]) -> &'a mut Buffer {
        let buf = Self::buffer(slot, d, data.len());
        buf.write(data);
        buf
    }
}

impl MetalAmxEngine {
    pub(super) fn commit_binary_tiles(
        &self,
        columns: &[Vec<u64>],
        width: usize,
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        let _pool = Pool::new();
        let tw = self.device.job(privacy).upload(&simd_twiddles(ROOTS));
        let mut scratch = BinaryTileScratch::default();
        spliff_cpu::global::commit_packed_with_privacy(columns, width, chunks, privacy, |t| {
            self.binary_tile(t, &tw, &mut scratch, privacy)
        })
    }

    fn binary_tile(
        &self,
        t: &spliff_cpu::global::Tile<'_>,
        tw: &Buffer,
        scratch: &mut BinaryTileScratch,
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        let pool = Pool::new();
        let d = &self.device.job(privacy);
        let cols = t.w.len() / t.stride;
        // commit_packed checks the complete selector intervals across tiles.
        let hot = match privacy {
            PrivacyMode::ZkConstantTime => OneHotPlan::default(),
            PrivacyMode::ZkStructuralZeroSkip => OneHotPlan::new(&t.spec, 1),
        };
        let skip = privacy == PrivacyMode::ZkStructuralZeroSkip;
        let active: Vec<_> = (0..t.stride / 8)
            .filter(|&i| {
                if !skip {
                    return true;
                }
                let mask = hot.mask.get(i * 8..i * 8 + 8).unwrap_or(&[0; 8]);
                if mask == [u32::MAX; 8] {
                    return false;
                }
                t.w.chunks_exact(t.stride).any(|col| {
                    col[i * 8..i * 8 + 8]
                        .iter()
                        .zip(mask)
                        .any(|(&w, &m)| w & !m != 0)
                })
            })
            .map(|i| i as u32)
            .collect();
        if active.is_empty() && hot.chunks.is_empty() {
            return Ok(vec![0; cols * SLOTS * 2]);
        }
        let splits = active.len().div_ceil(32);
        let shape = BinaryTileScratch::upload(
            &mut scratch.shape,
            d,
            &[
                t.spec.num_wires,
                0,
                0,
                cols as u32,
                1,
                t.stride as u32,
                cols as u32,
                0,
                0,
                active.len() as u32,
                splits as u32,
                0,
                hot.chunks.len() as u32,
                cols as u32,
                skip as u32,
            ],
        );
        let w = BinaryTileScratch::upload(&mut scratch.w, d, &t.w);
        let rings = BinaryTileScratch::upload(&mut scratch.rings, d, &active);
        let key = BinaryTileScratch::buffer(&mut scratch.key, d, t.stride / 8 * SLOTS * 4);
        plan::native_key(key, 0, t.key);
        let words = if splits > 1 {
            splits * cols * SLOTS * 2
        } else {
            0
        };
        let partial = BinaryTileScratch::buffer(&mut scratch.partial, d, words);
        let mask = BinaryTileScratch::upload(&mut scratch.mask, d, &hot.mask);
        let cm = BinaryTileScratch::buffer(&mut scratch.cm, d, cols * SLOTS * 2);
        let chunks = BinaryTileScratch::upload(&mut scratch.chunks, d, hot.chunks.as_flattened());
        let selectors = BinaryTileScratch::buffer(
            &mut scratch.selectors,
            d,
            (cols * hot.chunks.len()).div_ceil(2),
        );
        let powers = BinaryTileScratch::upload(&mut scratch.powers, d, &hot.powers);
        let mut cmd = d.commands(&pool);
        // SAFETY: buffers above use the exact packed global tile dimensions.
        unsafe {
            encode_b4(
                &mut cmd,
                cols,
                splits,
                hot.chunks.len(),
                [
                    &*shape,
                    &*w,
                    &*rings,
                    tw,
                    &*key,
                    &*partial,
                    &*mask,
                    &*cm,
                    &*chunks,
                    &*selectors,
                    &*powers,
                ],
            );
        }
        cmd.commit().wait();
        // SAFETY: the encoder has finished writing every image.
        let data = unsafe { cm.read(cols * SLOTS * 2) };
        Ok(data.to_vec())
    }
}

#[cfg(test)]
#[test]
fn direct_hint_suffix_matches_cpu() {
    use spliff_core::BitSliceOp::Hint;
    struct Example(u64);
    impl TableInputStream for Example {
        fn total_rows(&self) -> u64 {
            self.0
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
            for (wire, words) in h.chunks_mut(n.div_ceil(32)).enumerate() {
                for (j, x) in words.iter_mut().enumerate() {
                    let group = start as u32 / 32 + j as u32;
                    *x = (wire as u32 + group + 1).wrapping_mul(0x9e3779b9);
                }
            }
            // Force untrusted high padding to ones.
            if n % 32 != 0 {
                for plane in h.chunks_mut(n.div_ceil(32)) {
                    *plane.last_mut().unwrap() |= !0u32 << (n % 32);
                }
            }
        }
    }
    let gpu = MetalAmxEngine::try_new().unwrap();
    let cpu = spliff_cpu::CpuEngine::new();
    for (width, first, n) in [
        (256u32, 2, 67),
        (22784, 192, 129),
        (94464, 192, 131),
        (23296, 192, 257),
        (45312, 192, 1025),
        (57600, 192, 513),
    ] {
        let mut t = TableSpec {
            name: String::new(),
            num_wires: width,
            public_ties: 0,
            num_hints: width - first,
            onehot_chunks: vec![],
            constraints: vec![],
            forward_schedule: (first..width)
                .map(|dst| Hint {
                    dst,
                    hint_idx: dst - first,
                })
                .collect(),
        };
        assert_eq!(hint_suffix(&t), Some(first));
        let run = |e: &dyn FusedTableEngine| {
            e.prove_table_fused(0, &t, &Example(n), &[9; 32], PrivacyMode::default())
        };
        let (a, b) = (run(&cpu), run(&gpu));
        assert_eq!(a.panel_commitments_digest, b.panel_commitments_digest);
        assert_eq!(a.folded_z, b.folded_z);
        assert_eq!(a.folded_b4_cm, b.folded_b4_cm);
        t.forward_schedule.swap(0, 1);
        assert_eq!(hint_suffix(&t), None);
    }
}
