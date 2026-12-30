use crate::{
    plan,
    runtime::{Buffer, Device, Kernel, Pending, Pool},
    CompactHash, MetalAmxEngine,
};
use rayon::prelude::*;
use spliff_core::{field::B4_RANK, B4Ring, PrivacyMode, TableSpec};
use spliff_cpu::{
    b4::SLOTS,
    panel::{Panel, Products, Reduction, Session},
};
use spliff_prover::{FoldedTableState, FusedTableEngine, TableInputStream};
use std::time::Instant;

use spliff_core::b4::{simd_twiddles, OneHotPlan, ROOTS};

// K is a transcript parameter. Only the physical grid grows.
const MAX_PANELS: usize = 8;
const WIDE_COLS: usize = 1024;
const STRIPE_RINGS: usize = 16;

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

fn batch_limit(s: &Session) -> usize {
    // Cap any expanded plane, projection or selector array at 16 MiB
    // per slot, unless even a single panel is larger.
    let per_panel = (s.capacity * s.pack).div_ceil(32)
        * (s.spec.num_hints as usize + s.spec.public_ties as usize);
    let largest = per_panel
        .max(s.capacity * s.vstride.max(s.hot.chunks.len()))
        .max(1);
    s.count
        .min(MAX_PANELS)
        .min((4 * 1024 * 1024 / largest).max(1))
        .max(1)
}

// More columns already supply independent groups. Recycle the same
// partial-sum budget instead of multiplying it by the batch length.
fn splits(s: &Session, panels: usize) -> usize {
    (s.stride / 8)
        .div_ceil(32)
        .min(8usize.div_ceil(panels).max(2))
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Table(&'a dyn TableInputStream),
    Direct(CompactHash, &'a [u32]),
}

struct Static {
    j: Buffer,
    bias: Buffer,
    compiled: u32,
    chunks: Buffer,
    mask: Buffer,
    powers: Buffer,
    program: Buffer,
    steps: u32,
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
    active: Buffer,
    inputs: Buffer,
    planes: Buffer,
    w: Buffer,
    v: Buffer,
    cm: Buffer,
    gram: Buffer,
}
impl Slot {
    fn new(
        d: &Device,
        s: &Session,
        a: &Static,
        direct: Option<CompactHash>,
        panels: usize,
    ) -> Self {
        let cols = s.capacity * panels;
        let product_buffer = |words| d.buffer(if s.j.is_empty() { 0 } else { words });
        let words = (cols * s.pack).div_ceil(32);
        let in_words = direct.map_or(
            words * (s.spec.num_hints as usize + s.spec.public_ties as usize),
            |hash| cols * s.pack * hash.input_words(),
        );
        assert!(in_words <= u32::MAX as usize && cols * s.vstride <= u32::MAX as usize);
        Self {
            bin1: product_buffer(256 * cols),
            z: product_buffer(panels * s.stride * 32),
            shape: d.buffer(14),
            direct: direct.is_some(),
            selectors: product_buffer(s.hot.chunks.len() * cols),
            splits: splits(s, panels),
            check: d.buffer(50),
            active: d.buffer(s.stride / 8),
            inputs: d.buffer(in_words),
            planes: d.buffer(if direct.is_none() && a.compiled == 0 {
                words * s.spec.num_wires as usize
            } else {
                0
            }),
            w: d.buffer(cols * s.stride),
            v: product_buffer(cols * s.vstride),
            cm: product_buffer(cols * SLOTS * 2),
            gram: product_buffer(cols * s.capacity),
        }
    }
    fn setup(&mut self, s: &Session, p: &Panel, grid: Grid, a: &Static, kind: u32) {
        let t = s.spec;
        let mut active = p.active.clone();
        if !s.hot.mask.is_empty() {
            active.retain(|&r| {
                let start = r as usize * 8;
                s.hot.mask[start..start + 8].iter().any(|&x| x != u32::MAX)
            });
        }
        self.shape.write(&[
            t.num_wires,
            t.public_ties,
            a.steps,
            grid.rows as u32,
            s.pack as u32,
            s.stride as u32,
            grid.cols as u32,
            s.cone.rows.len() as u32,
            s.vstride as u32,
            active.len() as u32,
            self.splits as u32,
            kind,
            s.hot.chunks.len() as u32,
            s.capacity as u32,
        ]);
        self.check.write(&[0]);
        self.active.write(&active);
    }
    fn fill(&mut self, s: &Session, panels: &[Panel], a: &Static, source: Source<'_>) -> Grid {
        let grid = Grid::new(panels);
        // Only the last panel can be short. The first active list is
        // a superset for the final, zero-padded column.
        let p = &panels[0];
        match source {
            Source::Table(stream) => {
                self.setup(s, p, grid, a, a.compiled);
                self.inputs.write(&s.read_batch(stream, p.start, grid.rows));
            }
            Source::Direct(hash, input) => {
                self.setup(s, p, grid, a, hash as u32);
                let width = hash.input_words();
                let offset = p.start as usize * width;
                self.inputs
                    .write(&input[offset..offset + grid.rows * width]);
                s.record_batch(grid.rows);
            }
        }
        grid
    }
    fn trace<'a>(
        &'a self,
        d: &'a Device,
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
                    32,
                );
                return cmd.commit();
            }
            if a.compiled != 0 {
                cmd.dispatch(
                    Kernel::compiled_table,
                    &[&self.shape, &self.inputs, &self.w],
                    [grid.cols.div_ceil(32), 1, 1],
                    32,
                );
                return cmd.commit();
            }
            cmd.dispatch(
                Kernel::bitslice_trace_32,
                &[&self.shape, &a.program, &self.inputs, &self.planes],
                [grid.rows.div_ceil(32), 1, 1],
                32,
            );
            cmd.dispatch(
                Kernel::pack_columns,
                &[&self.shape, &self.planes, &self.w],
                [s.stride, grid.cols, 1],
                32,
            );
        }
        cmd.commit()
    }
    fn submit<'a>(
        &'a self,
        d: &'a Device,
        pool: &'a Pool,
        a: &'a Static,
        s: &Session,
        grid: Grid,
    ) -> Pending<'a> {
        let mut cmd = d.commands(pool);
        let tiles = grid.cols.min(s.capacity).div_ceil(4);
        let splits = self.splits;
        // SAFETY: the queue orders these reads after trace and packing.
        unsafe {
            if !self.direct {
                cmd.dispatch(
                    Kernel::pack_cone,
                    &[&self.shape, &self.w, &a.indices, &self.v, &self.check],
                    [s.vstride, grid.cols, 1],
                    32,
                );
            }
            if grid.cols == WIDE_COLS && !a.starts.is_empty() {
                self.encode_wide(&mut cmd, a);
            } else {
                encode_b4(
                    &mut cmd,
                    grid.cols,
                    splits,
                    s.hot.chunks.len(),
                    [
                        &self.shape,
                        &self.w,
                        &self.active,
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
            cmd.dispatch(
                Kernel::bin1_packed,
                &[&self.shape, &self.w, &a.j, &self.bin1, &a.bias],
                [grid.cols.div_ceil(8), 64, 1],
                32,
            );
            cmd.dispatch(
                Kernel::gram_popcount_simd,
                &[&self.shape, &self.v, &self.gram],
                [tiles, tiles, grid.panels],
                32,
            );
        }
        cmd.commit()
    }
    // SAFETY: full dense grid only. Each 16-ring stripe fits the
    // shared scratch. The same serial queue orders the two slots.
    unsafe fn encode_wide<'a>(&'a self, cmd: &mut crate::runtime::Commands<'a>, a: &'a Static) {
        for start in &a.starts {
            cmd.dispatch(
                Kernel::b4_ntt_stripe,
                &[&self.shape, &self.w, &self.active, &a.tw, &a.stripe, start],
                [WIDE_COLS / 16, 2, STRIPE_RINGS],
                512,
            );
            cmd.dispatch(
                Kernel::b4_rank_stripe,
                &[
                    &self.shape,
                    &a.stripe,
                    &self.active,
                    &a.key,
                    &a.partial,
                    start,
                ],
                [512, 1, 1],
                256,
            );
        }
        cmd.dispatch(
            Kernel::b4_finish_stripe,
            &[&a.partial, &self.cm],
            [32, B4_RANK * 16, 1],
            256,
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
        let selectors = unsafe { self.selectors.read(s.hot.chunks.len() * grid.cols) };
        assert!(selectors.iter().all(|&x| x <= 8192), "multi-hot selector");
        let images = unsafe { self.cm.read(grid.cols * SLOTS * 2) };
        let gram = unsafe { self.gram.read(panels.iter().map(|p| p.cols * p.cols).sum()) };
        let bin1 = unsafe { self.bin1.read(256 * grid.cols) };
        let signed = |data: &[u32]| data.iter().map(|&x| x as i32).collect::<Vec<_>>();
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
            let gram = signed(&gram[offset..offset + p.cols * p.cols]);
            let bin1 = signed(&bin1[base * 256..(base + p.cols) * 256]);
            s.bind(&mut p, &cm, &gram, &bin1);
            // The trace timer covers the batch once.
            let trace_ms = if i == 0 { trace_ms } else { 0. };
            (
                p,
                Products {
                    cm,
                    gram,
                    bin1,
                    z: Vec::new(),
                    trace_ms,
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
        d: &'a Device,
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
                32,
            );
        }
        cmd.commit()
    }
}

// One slot per in-flight grid. Bind one grid while the GPU produces the next.
struct Pipeline<'a> {
    d: &'a Device,
    source: Source<'a>,
    plan: Static,
    slots: Vec<Slot>,
    alpha: Vec<Buffer>,
    limit: usize,
}
impl<'a> Pipeline<'a> {
    fn new(d: &'a Device, s: &Session, source: Source<'a>) -> Self {
        let plan = Static::new(d, s);
        let direct = match source {
            Source::Direct(h, _) => Some(h),
            Source::Table(_) => None,
        };
        let limit = batch_limit(s);
        let n = s.count.div_ceil(limit).min(2);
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
        let mut pending = Vec::with_capacity(self.slots.len());
        let mut results = Vec::with_capacity(range.len());
        for (slot, first) in self.slots.iter_mut().zip(range.clone().step_by(self.limit)) {
            let panels: Vec<_> = (first..range.end.min(first + self.limit))
                .map(|i| s.panel(i))
                .collect();
            let grid = slot.fill(s, &panels, &self.plan, self.source);
            let trace = slot.trace(self.d, &pool, &self.plan, s, grid);
            let submitted = slot.submit(self.d, &pool, &self.plan, s, grid);
            pending.push((&*slot, panels, grid, trace, submitted));
        }
        let mut folds = Vec::with_capacity(pending.len());
        for ((slot, panels, grid, trace, submitted), alpha) in
            pending.into_iter().zip(&mut self.alpha)
        {
            let trace_ms = trace.wait();
            submitted.wait();
            if let Some(out) = output.take() {
                // SAFETY: the direct trace of the first column wrote the check buffer.
                out.copy_from_slice(unsafe { slot.check.read(out.len()) });
            }
            let products = slot.bind(s, panels, grid, trace_ms, binding);
            let fold = slot.fold(self.d, &pool, s, &products, alpha);
            folds.push((slot, products, fold));
        }
        for (slot, mut batch, fold) in folds {
            fold.wait();
            // SAFETY: the fold wrote all 32 signed coordinates per word.
            let z = unsafe { slot.z.read(batch.len() * s.stride * 32) };
            for ((_, products), row) in batch.iter_mut().zip(z.chunks_exact(s.stride * 32)) {
                products.z = row.iter().map(|&x| x as i32).collect();
            }
            results.extend(batch);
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
            let mut pipeline = Pipeline::new(&self.device, s, source);
            // One ordered consumer overlaps the table digest and signed
            // image reduction with the next batch. No Metal objects leave
            // the producer thread. cpu+metal schedules separate CPU panels.
            std::thread::scope(|scope| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<(Panel, Products)>>(0);
                scope.spawn(|| {
                    for batch in rx {
                        for (p, products) in batch {
                            result.push(s, &p, products);
                        }
                    }
                });
                let n = pipeline.slots.len() * pipeline.limit;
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
    fn new(d: &Device, s: &Session) -> Self {
        let spec = s.spec;
        assert!(
            spec.forward_schedule.len() <= u32::MAX as usize / 10
                && s.cone.rows.len() <= u32::MAX as usize / s.pack
        );
        let hot = &s.hot;
        let compiled = plan::compiled(spec);
        let program = if compiled == 0 {
            plan::windows(spec)
        } else {
            Vec::new()
        };
        // Each signed mask pair becomes one XOR, one AND and one
        // popcount per word. Subtract the public row bias once.
        let mut masks = s.j.clone();
        let (diff, neg) = masks.split_at_mut(s.j.len() / 2);
        let mut bias = [0u32; 256];
        for ((x, y), b) in diff
            .chunks_exact_mut(s.stride)
            .zip(neg.chunks_exact(s.stride))
            .zip(&mut bias)
        {
            for (a, &n) in x.iter_mut().zip(y) {
                *a ^= n;
                *b += (*a & n).count_ones();
            }
        }
        let limit = batch_limit(s);
        let wide = !s.j.is_empty()
            && hot.chunks.is_empty()
            && s.capacity * limit == WIDE_COLS
            && s.rows.div_ceil(s.pack as u64) >= WIDE_COLS as u64;
        let starts = if wide {
            (0..s.stride / 8)
                .step_by(STRIPE_RINGS)
                .map(|first| d.upload(&[first as u32]))
                .collect()
        } else {
            Vec::new()
        };
        Self {
            starts,
            partial: d.buffer(if s.j.is_empty() {
                0
            } else {
                splits(s, limit) * s.capacity * limit * SLOTS * 2
            }),
            stripe: d.buffer(if wide {
                STRIPE_RINGS * WIDE_COLS * 512
            } else {
                0
            }),
            j: d.upload(&masks),
            bias: d.upload(&bias),
            compiled,
            mask: d.upload(&hot.mask),
            powers: d.upload(&hot.powers),
            chunks: d.upload(hot.chunks.as_flattened()),
            steps: program.len() as u32,
            program: d.upload(&program),
            indices: if s.j.is_empty() {
                d.buffer(0)
            } else {
                d.upload(&s.cone.encode())
            },
            tw: d.upload(&simd_twiddles(ROOTS)),
            key: if s.j.is_empty() {
                d.buffer(0)
            } else {
                d.upload(&plan::key(&s.plan.key[..s.stride / 8 * SLOTS * 2]))
            },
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
        let mut pipeline = Pipeline::new(&self.device, s, Source::Table(stream));
        lane.process(pipeline.limit * pipeline.slots.len(), |indices| {
            let mut parts = pipeline
                .batch(s, indices, Binding::Composite, None)
                .into_iter()
                .map(|(p, products)| Batch::single(s, p, products));
            let mut batch = parts.next().expect("empty panel range");
            for part in parts {
                batch.append(part);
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
        let mut s = Session::new(&layout, rows, seed, PrivacyMode::ZkConstantTime);
        s.vstride = (pairs * s.pack).div_ceil(128) * 4;
        Ok(self.execute(0, &s, Source::Direct(hash, input), first_output, start))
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
    cmd.dispatch(
        Kernel::b4_ntt_commit_1pass,
        &[shape, w, active, tw, key, partial, mask],
        [cols.div_ceil(16), 2, splits],
        512,
    );
    cmd.dispatch(
        Kernel::b4_reduce,
        &[shape, partial, cm],
        [cols * B4_RANK, 1, 1],
        256,
    );
    if nchunks != 0 {
        cmd.dispatch(
            Kernel::hot_indices,
            &[shape, w, chunks, selectors],
            [cols.div_ceil(32), nchunks, 1],
            32,
        );
        cmd.dispatch(
            Kernel::hot_gather,
            &[shape, chunks, selectors, powers, key, cm],
            [SLOTS, cols.div_ceil(32), 1],
            32,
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
        spliff_core::b4::layout(spec.num_wires as usize)
            .ok_or(spliff_prover::ProveError::Unsupported)?;
        let s = Session::for_trace(spec, input.total_rows(), privacy);
        let pool = Pool::new();
        let d = &self.device;
        let plan = Static::new(d, &s);
        let limit = batch_limit(&s);
        let mut slot = Slot::new(d, &s, &plan, None, limit);
        for first in (0..s.count).step_by(limit) {
            let panels: Vec<_> = (first..s.count.min(first + limit))
                .map(|i| s.panel(i))
                .collect();
            let grid = slot.fill(&s, &panels, &plan, Source::Table(input));
            slot.trace(d, &pool, &plan, &s, grid).wait();
            // SAFETY: trace completed, and each callback finishes before reuse.
            let words = unsafe { slot.w.read(grid.cols * s.stride) };
            for (panel, w) in panels.iter().zip(words.chunks(s.capacity * s.stride)) {
                sink(panel.rows, s.pack, w)?;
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
    fn buffer<'a>(slot: &'a mut Option<Buffer>, d: &Device, words: usize) -> &'a mut Buffer {
        if slot.as_ref().is_none_or(|b| b.len() < words) {
            *slot = Some(d.buffer(words));
        }
        slot.as_mut().unwrap()
    }

    fn upload<'a>(slot: &'a mut Option<Buffer>, d: &Device, data: &[u32]) -> &'a mut Buffer {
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
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        let _pool = Pool::new();
        let tw = self.device.upload(&simd_twiddles(ROOTS));
        let mut scratch = BinaryTileScratch::default();
        spliff_cpu::global::commit_packed(columns, width, chunks, |t| {
            self.binary_tile(t, &tw, &mut scratch)
        })
    }

    fn binary_tile(
        &self,
        t: &spliff_cpu::global::Tile<'_>,
        tw: &Buffer,
        scratch: &mut BinaryTileScratch,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        let pool = Pool::new();
        let d = &self.device;
        let cols = t.w.len() / t.stride;
        let hot = OneHotPlan::new(&t.spec, 1);
        let active: Vec<_> = (0..t.stride / 8)
            .filter(|&i| {
                hot.mask.is_empty() || hot.mask[i * 8..][..8].iter().any(|&m| m != u32::MAX)
            })
            .map(|i| i as u32)
            .collect();
        let splits = (t.stride / 8).div_ceil(32);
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
            ],
        );
        let w = BinaryTileScratch::upload(&mut scratch.w, d, &t.w);
        let rings = BinaryTileScratch::upload(&mut scratch.rings, d, &active);
        let key = BinaryTileScratch::upload(
            &mut scratch.key,
            d,
            &plan::key(&spliff_cpu::b4::Plan::new(t.key).key),
        );
        let partial = BinaryTileScratch::buffer(&mut scratch.partial, d, splits * cols * SLOTS * 2);
        let mask = BinaryTileScratch::upload(&mut scratch.mask, d, &hot.mask);
        let cm = BinaryTileScratch::buffer(&mut scratch.cm, d, cols * SLOTS * 2);
        let chunks = BinaryTileScratch::upload(&mut scratch.chunks, d, hot.chunks.as_flattened());
        let selectors =
            BinaryTileScratch::buffer(&mut scratch.selectors, d, cols * hot.chunks.len());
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
        // SAFETY: encoder has finished filling both buffers.
        if unsafe { selectors.read(cols * hot.chunks.len()) }
            .iter()
            .any(|&x| x > 8192)
        {
            return Err(spliff_prover::ProveError::InvalidRow);
        }
        let data = unsafe { cm.read(cols * SLOTS * 2) };
        Ok(data.to_vec())
    }
}
