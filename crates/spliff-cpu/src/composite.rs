//! Heterogeneous Stage 1. One scoped thread owns each device's native
//! context for the table. Only the coordinator mutates the ordered fold.
#[cfg(test)]
mod projection_tests;
mod transcript;
use crate::{
    panel::{self, Panel, Products, Reduction, Session},
    CpuEngine, Scratch,
};
use rayon::prelude::*;
use spliff_core::{field::B4_RANK, B4Ring, PrivacyMode, SrelBundle, TableSpec, E4};
use spliff_prover::{
    stage1::{FoldedLayout, ResidentFold},
    FoldedTableState, FusedTableEngine, ProveError, TableInputStream,
};
use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
pub use transcript::{Fragment, PanelChain};
use zeroize::Zeroize;

/// Backends keep their own per-table allocations, feed one or several
/// contiguous panels at a time, and never reseed a subrange as a new table.
pub trait PanelWorker: Send + Sync {
    /// A device may support replay batches only (for example XDNA).
    fn shared_engine(&self) -> Option<&dyn FusedTableEngine> {
        None
    }
    fn label(&self) -> &'static str;
    fn run(
        &self,
        s: &Session,
        input: &dyn TableInputStream,
        lane: &mut Lane<'_>,
    ) -> Result<(), String>;
}

// A model worker can be shared with the forward pass without duplicating
// its queue, immutable panels or cache directory.
impl<W: PanelWorker + ?Sized> PanelWorker for Arc<W> {
    fn shared_engine(&self) -> Option<&dyn FusedTableEngine> {
        self.as_ref().shared_engine()
    }
    fn label(&self) -> &'static str {
        self.as_ref().label()
    }
    fn run(
        &self,
        s: &Session,
        input: &dyn TableInputStream,
        lane: &mut Lane<'_>,
    ) -> Result<(), String> {
        self.as_ref().run(s, input, lane)
    }
}

/// Folded with the *global* beta signs. One unpadded fragment per panel.
pub struct Batch {
    pub fragments: Vec<Fragment>,
    pub z: Vec<i32>,
    pub cm: Vec<B4Ring>,
    pub trace_ms: f64,
}

impl Zeroize for Batch {
    fn zeroize(&mut self) {
        self.fragments.zeroize();
        crate::wipe(&mut self.z);
        crate::wipe(&mut self.cm);
    }
}

impl Batch {
    pub fn append(&mut self, next: Self) {
        self.append_with_privacy(next, PrivacyMode::default());
    }

    pub fn append_with_privacy(&mut self, next: Self, privacy: PrivacyMode) {
        self.merge(&mut Scratch(next, privacy));
    }

    fn merge(&mut self, next: &mut Self) {
        self.fragments.append(&mut next.fragments);
        panel::add_fold(&mut self.z, &mut self.cm, &next.z, &next.cm);
        self.trace_ms += next.trace_ms;
    }
    pub fn single(s: &Session, p: Panel, mut products: Products) -> Self {
        let mut batch = Self::buffer(0);
        batch.set_single(s, &p, &mut products);
        if s.privacy == PrivacyMode::ZkConstantTime {
            crate::wipe(&mut products.cm);
            crate::wipe(&mut products.gram);
            crate::wipe(&mut products.bin1);
        }
        batch
    }

    pub(super) fn buffer(words: usize) -> Self {
        Self {
            fragments: Vec::with_capacity(1),
            z: Vec::with_capacity(words),
            cm: vec![B4Ring::default(); B4_RANK],
            trace_ms: 0.,
        }
    }

    pub(super) fn set_single(&mut self, s: &Session, p: &Panel, products: &mut Products) {
        self.fragments.clear();
        self.fragments.push(p.root.expect("unbound panel"));
        self.trace_ms = products.trace_ms;
        let beta = s.beta(p.index);
        self.cm.fill(B4Ring::default());
        panel::fold_images(&mut self.cm, p, &products.cm, beta);
        std::mem::swap(&mut self.z, &mut products.z);
        assert_eq!(self.z.len(), s.stride * 32);
        self.z.truncate(s.pack * s.spec.num_wires as usize);
        if beta < 0 {
            for v in &mut self.z {
                *v = v.checked_neg().expect("fold too wide");
            }
        }
    }
}

impl PanelWorker for CpuEngine {
    fn shared_engine(&self) -> Option<&dyn FusedTableEngine> {
        Some(self)
    }
    fn label(&self) -> &'static str {
        self.name()
    }
    fn run(
        &self,
        s: &Session,
        input: &dyn TableInputStream,
        lane: &mut Lane<'_>,
    ) -> Result<(), String> {
        lane.process(1, |r| {
            let mut batch = Batch::buffer(s.stride * 32);
            self.batch(s, r.start, input, &mut batch);
            Ok(batch)
        })
    }
}

struct Queue {
    next: AtomicUsize,
    reduced: AtomicUsize,
    cancel: AtomicBool,
    count: usize,
    window: usize,
    micros: Vec<AtomicU64>,
}

impl Queue {
    fn claim(&self, id: usize, max: usize) -> Option<Range<usize>> {
        loop {
            let start = self.next.load(Relaxed);
            if start == self.count || self.cancel.load(Acquire) {
                return None;
            }
            let end = self.count.min(self.reduced.load(Acquire).saturating_add(self.window));
            let fastest = self.micros.iter().map(|x| x.load(Relaxed)).min().unwrap();
            let own = self.micros[id].load(Relaxed);
            let slow_threshold = fastest.saturating_mul(2);
            // Let the fastest accelerator claim panel 0 first so a 20x-slower
            // CPU worker never blocks the head of the ordered reduction window.
            if start == 0 && own > slow_threshold {
                thread::yield_now();
                if self.next.load(Relaxed) == 0 {
                    thread::sleep(Duration::from_micros(150));
                    continue;
                }
            }
            let remaining = self.count - start;
            let budget = if own > slow_threshold {
                // Budget slow workers against the aggregate active throughput rate
                // sum_i (1 / micros[i]) so parallel slow workers contribute until
                // another panel would finish after the rest of the fleet drains the tail.
                const SCALE: u128 = 1 << 32;
                let own_scaled = (own as u128) * SCALE;
                let scaled_work: u128 = self
                    .micros
                    .iter()
                    .map(|v| v.load(Relaxed))
                    .filter(|&us| us != u64::MAX)
                    .map(|us| own_scaled.div_ceil(us.max(1) as u128))
                    .sum();
                ((remaining as u128) * SCALE) / scaled_work.max(1)
            } else {
                (remaining as u128 * fastest as u128) / own as u128
            };
            // Once the tail is too short, retire the worker. Leave
            // no stale estimate that could strand the last range if a
            // faster peer subsequently slows down. There is always at
            // least one eligible worker: the last active estimate is
            // compared against itself.
            if budget == 0 {
                self.micros[id].store(u64::MAX, SeqCst);
                if self.micros.iter().any(|v| v.load(SeqCst) != u64::MAX) {
                    return None;
                }
                self.micros[id].store(own, SeqCst);
                continue;
            }
            if start >= end {
                thread::park_timeout(Duration::from_micros(200));
                continue;
            }
            let stop = end.min(start + max.min(budget as usize));
            if self
                .next
                .compare_exchange_weak(start, stop, Relaxed, Relaxed)
                .is_ok()
            {
                return Some(start..stop);
            }
        }
    }
}

pub struct Lane<'a> {
    queue: &'a Queue,
    id: usize,
    tx: mpsc::Sender<(Range<usize>, Scratch<Batch>)>,
    z_len: usize,
    privacy: PrivacyMode,
    panels: usize,
    estimate: u64,
}
impl Lane<'_> {
    pub fn process(
        &mut self,
        max_batch: usize,
        mut execute: impl FnMut(Range<usize>) -> Result<Batch, String>,
    ) -> Result<(), String> {
        assert!(max_batch > 0);
        while let Some(range) = self.queue.claim(self.id, max_batch) {
            let start = Instant::now();
            let batch = Scratch(execute(range.clone())?, self.privacy);
            if batch.fragments.len() != range.len()
                || batch.z.len() != self.z_len
                || batch.cm.len() != B4_RANK
            {
                return Err("incomplete panel batch".into());
            }
            let sample = (start.elapsed().as_micros() / range.len() as u128).max(1) as u64;
            let cell = &self.queue.micros[self.id];
            let ema = if self.panels == 0 {
                sample
            } else {
                (3 * cell.load(Relaxed) + sample) / 4
            };
            self.estimate = ema;
            cell.store(ema, Relaxed);
            self.panels += range.len();
            self.tx
                .send((range, batch))
                .map_err(|_| "reducer stopped")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct WorkerStats {
    pub device: &'static str,
    pub panels: usize,
    pub ms_per_panel: f64,
}

struct Worker {
    backend: Box<dyn PanelWorker>,
    initial_us: u64,
}
#[derive(Default)]
struct History {
    shape: (u32, usize, usize),
    stats: Vec<WorkerStats>,
}

pub struct CompositeEngine {
    workers: Vec<Worker>,
    cpu_threads: usize,
    history: Mutex<History>,
    model_owner: Option<Arc<dyn FusedTableEngine>>,
}
impl CompositeEngine {
    /// One CPU job per requested thread. Use `for_host` to reserve
    /// physical cores for accelerator feeders.
    pub fn new(cpu_threads: usize) -> Self {
        // Accelerator-only fleets still use Rayon for the host prover.
        crate::pin_rayon_pool();
        let mut e = Self {
            workers: vec![],
            cpu_threads,
            history: Mutex::default(),
            model_owner: None,
        };
        let isa = crate::Isa::detect();
        for _ in 0..cpu_threads {
            e.add(CpuEngine { isa }, Duration::from_millis(40));
        }
        e
    }
    pub fn for_host(feeders: usize) -> Self {
        let n = rayon::current_num_threads()
            .min(crate::physical_core_count())
            .saturating_sub(feeders);
        Self::new(n.max(1))
    }
    /// The cold start estimate is per worker, not whole-device throughput.
    pub fn add(&mut self, backend: impl PanelWorker + 'static, initial: Duration) {
        self.workers.push(Worker {
            backend: Box::new(backend),
            initial_us: initial.as_micros().clamp(1, 1u128 << 60) as u64,
        });
    }
    /// Register the device used for the forward pass. Only the last
    /// explicitly registered model owner answers cache queries, even if
    /// another worker has an identically named and shaped panel.
    pub fn add_model_worker<W: PanelWorker + FusedTableEngine + 'static>(
        &mut self,
        backend: Arc<W>,
        initial: Duration,
    ) {
        self.model_owner = Some(backend.clone());
        self.add(backend, initial);
    }
    pub fn last_stats(&self) -> Vec<WorkerStats> {
        self.history
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
            .clone()
    }

    pub fn try_prove_table(
        &self,
        idx: u16,
        spec: &TableSpec,
        input: &dyn TableInputStream,
        seed: &[u8; 32],
        mode: PrivacyMode,
    ) -> Result<FoldedTableState, String> {
        if self.workers.is_empty() {
            return Err("no panel workers".into());
        }
        let begin = Instant::now();
        let rows = input.total_rows();
        let (pack, _) = spliff_core::b4::layout(spec.num_wires as usize)
            .ok_or("unsupported table width")?;
        if rows.div_ceil(pack as u64) > i32::MAX as u64 / 127 {
            return Err("table exceeds signed fold capacity".into());
        }
        if !spec.check_schedule() {
            return Err("invalid table schedule".into());
        }
        let s = Session::new(spec, rows, seed, mode);
        let mut reduction = Reduction::new(&s, idx, self.name());
        let shape = (
            spec.num_wires,
            s.cone.rows.len(),
            spec.forward_schedule.len(),
        );
        // Serialize calls sharing native queues. Two simultaneous tables
        // must never hold each other's fastest device while waiting for work.
        let mut history = self.history.lock().unwrap_or_else(|e| e.into_inner());
        let micros: Vec<_> = self
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let prior = history.stats.get(i).filter(|_| history.shape == shape);
                AtomicU64::new(prior.map_or(w.initial_us, |p| {
                    ((p.ms_per_panel * 1e3).round() as u64).max(1)
                }))
            })
            .collect();

        // Allow a GPU to execute at least a slow worker's worth of
        // panels before backpressure. Bound memory even for a bad prior.
        let fastest = micros.iter().map(|v| v.load(Relaxed)).min().unwrap();
        let longest = micros.iter().map(|v| v.load(Relaxed)).max().unwrap();
        let skew = longest.div_ceil(fastest).min(256) as usize;
        let q = Queue {
            count: s.count,
            window: (self.workers.len() * 4 + 4 * skew).clamp(128, 512),
            next: AtomicUsize::new(0),
            reduced: AtomicUsize::new(0),
            cancel: AtomicBool::new(false),
            micros,
        };
        // Feeders own the first slots. At equal cost, start CPU jobs in
        // placement order so a short table reaches the fastest cores first.
        let feeders = self.workers.len() - self.cpu_threads;
        let placement = |id: usize| {
            if id < self.cpu_threads {
                feeders + id
            } else {
                id - self.cpu_threads
            }
        };
        let mut spawn_order: Vec<usize> = (0..self.workers.len()).collect();
        spawn_order.sort_unstable_by_key(|&id| (q.micros[id].load(Relaxed), placement(id)));
        let stats = thread::scope(|scope| -> Result<Vec<_>, String> {
            // Cancellation also wakes backpressured workers if a driver
            // returns early or unwinds while owning an unfilled range.
            struct Cancel<'a>(&'a Queue);
            impl Drop for Cancel<'_> {
                fn drop(&mut self) {
                    self.0.cancel.store(true, Release);
                }
            }
            let _cancel = Cancel(&q);
            let (tx, rx) = mpsc::channel();
            let mut handles = Vec::new();
            for id in spawn_order {
                let w = &self.workers[id];
                let slot = placement(id);
                let mut lane = Lane {
                    queue: &q,
                    id,
                    tx: tx.clone(),
                    z_len: s.pack * spec.num_wires as usize,
                    privacy: s.privacy,
                    panels: 0,
                    estimate: q.micros[id].load(Relaxed),
                };
                let session = &s;
                handles.push((
                    id,
                    scope.spawn(move || -> Result<WorkerStats, String> {
                        let cancel = Cancel(lane.queue);
                        crate::affinity::worker(slot);
                        w.backend
                            .run(session, input, &mut lane)
                            .map_err(|e| format!("{}: {e}", w.backend.label()))?;
                        if lane.queue.micros[id].load(Relaxed) != u64::MAX
                            && lane.queue.next.load(Relaxed) < lane.queue.count
                            && !lane.queue.cancel.load(Acquire)
                        {
                            return Err("panel worker exited before queue drained".into());
                        }
                        let ms_per_panel = lane.estimate as f64 / 1e3;
                        let stats = WorkerStats {
                            device: w.backend.label(),
                            panels: lane.panels,
                            ms_per_panel,
                        };
                        std::mem::forget(cancel);
                        Ok(stats)
                    }),
                ));
            }
            drop(tx);
            let mut waiting: BTreeMap<usize, (Range<usize>, Scratch<Batch>)> = BTreeMap::new();
            let mut next = 0;
            for (range, mut batch) in rx {
                // Adjacent ranges can share a single integer and B4
                // accumulator even while a gap delays their transcripts.
                if let Some((prev, part)) = waiting
                    .range_mut(..range.start)
                    .next_back()
                    .map(|(_, v)| v)
                    .filter(|(r, _)| r.end == range.start)
                {
                    prev.end = range.end;
                    part.merge(&mut batch);
                } else {
                    assert!(waiting.insert(range.start, (range, batch)).is_none());
                }
                while let Some((indices, part)) = waiting.remove(&next) {
                    next = indices.end;
                    reduction.push_batch(&s, indices, &part);
                    q.reduced.store(next, Release);
                }
            }
            // Join all handles before propagating errors. Otherwise a second
            // panic on a dropped handle escapes the fallible scope.
            let joined: Vec<_> = handles
                .into_iter()
                .map(|(id, h)| (id, h.join()))
                .collect();
            let mut ordered: Vec<(usize, WorkerStats)> = joined
                .into_iter()
                .map(|(id, result)| Ok((id, result.map_err(|_| "panel worker panicked")??)))
                .collect::<Result<Vec<_>, String>>()?;
            ordered.sort_by_key(|(id, _)| *id);
            let stats = ordered.into_iter().map(|(_, st)| st).collect();
            if next != s.count {
                return Err("incomplete composite reduction".into());
            }
            Ok(stats)
        })?;
        *history = History { shape, stats };
        Ok(reduction.finish(&s, begin.elapsed().as_secs_f64() * 1e3))
    }
}
// Shared-column work is split *before* the commitment. Workers may
// complete out of order, but the consumer always sees ascending rows.
struct Window<'a> {
    input: &'a dyn TableInputStream,
    start: u64,
    rows: u64,
}
impl TableInputStream for Window<'_> {
    fn total_rows(&self) -> u64 {
        self.rows
    }
    fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
        assert!(start <= self.rows && n as u64 <= self.rows - start);
        self.input.fill_batch(self.start + start, n, p, h)
    }
}
impl CompositeEngine {
    fn shared(&self) -> Vec<(&dyn FusedTableEngine, u64)> {
        let mut engines: Vec<_> = self
            .workers
            .iter()
            .enumerate()
            .filter_map(|(i, w)| {
                // CPU replay workers each own one thread. For shared work
                // a single CpuEngine already schedules the whole Rayon pool.
                if i != 0 && i < self.cpu_threads {
                    return None;
                }
                let lanes = if i == 0 { self.cpu_threads.max(1) } else { 1 };
                Some((w.backend.shared_engine()?, w.initial_us.div_ceil(lanes as u64)))
            })
            .collect();
        engines.sort_by_key(|x| x.1);
        engines
    }

    // A session owns one device across transcript barriers. Only a shape
    // declined before use permits retrying another device or the host.
    fn try_shared<'a, T>(
        &'a self,
        mut start: impl FnMut(&'a dyn FusedTableEngine) -> Result<T, ProveError>,
    ) -> Result<T, ProveError> {
        for (engine, _) in self.shared() {
            match start(engine) {
                Err(ProveError::Unsupported) => continue,
                result => return result,
            }
        }
        Err(ProveError::Unsupported)
    }

    fn start_fold<'a>(
        &'a self,
        start: impl FnMut(&'a dyn FusedTableEngine) -> Result<Box<dyn ResidentFold + 'a>, ProveError>,
    ) -> Result<Box<dyn ResidentFold + 'a>, ProveError> {
        // Keep the context and its non-Send session on the calling thread.
        // A worker builds the universal PCS key and spectra during the trace.
        // Inside Rayon, avoid stealing other work while holding a device lock.
        if rayon::current_thread_index().is_some() {
            return self.try_shared(start);
        }
        rayon::in_place_scope(|scope| {
            scope.spawn(|_| {
                spliff_verify::pcs::PcsKey::universal();
            });
            self.try_shared(start)
        })
    }

    fn shares(&self, n: usize) -> Vec<(&dyn FusedTableEngine, Range<usize>)> {
        let engines = self.shared();
        if engines.is_empty() {
            return vec![];
        }
        let mut counts = vec![0usize; engines.len()];
        for _ in 0..n {
            let next = (0..engines.len())
                .min_by_key(|&i| (counts[i] + 1) as u128 * engines[i].1 as u128)
                .unwrap();
            counts[next] += 1;
        }
        let mut first = 0;
        engines
            .into_iter()
            .zip(counts)
            .filter_map(|((e, _), count)| {
                let start = first;
                first += count;
                (count != 0).then_some((e, start..first))
            })
            .collect()
    }
}
impl FusedTableEngine for CompositeEngine {
    fn accelerated_b4(&self) -> bool {
        self.workers
            .iter()
            .filter_map(|w| w.backend.shared_engine())
            .any(|e| e.accelerated_b4())
    }

    fn name(&self) -> &'static str {
        "spliff-composite"
    }

    // Projection can run while a resident trace owns its device queue.
    // Use the backend's independent model hooks directly, without taking
    // the replay scheduler lock or opening another trace session.
    fn project_cached_i16(
        &self,
        name: &str,
        first: usize,
        cols: usize,
        r: &[E4],
    ) -> Result<Vec<E4>, ProveError> {
        let owner = self.model_owner.as_ref().ok_or(ProveError::Unsupported)?;
        let values = owner.project_cached_i16(name, first, cols, r)?;
        if values.len() != cols {
            return Err(ProveError::Layout);
        }
        Ok(values)
    }

    fn project_i16(&self, weights: &[i16], r: &[E4]) -> Result<Vec<E4>, ProveError> {
        if r.is_empty() || weights.is_empty() || !weights.len().is_multiple_of(r.len()) {
            return Err(ProveError::Layout);
        }
        let values = self.try_shared(|e| e.project_i16(weights, r))?;
        if values.len() != weights.len() / r.len() {
            return Err(ProveError::Layout);
        }
        Ok(values)
    }

    fn dominance_raw(
        &self,
        raw: &[i64],
        shifts: &[u8],
        winner: usize,
        winner_q20: i32,
    ) -> Result<Vec<i64>, ProveError> {
        if raw.len() != shifts.len() || winner >= raw.len() {
            return Err(ProveError::Layout);
        }
        let margins = self.try_shared(|e| e.dominance_raw(raw, shifts, winner, winner_q20))?;
        if margins.len() != raw.len() - 1 {
            return Err(ProveError::Layout);
        }
        Ok(margins)
    }

    fn resident_digits(
        &self,
        digits: spliff_prover::stage1::DigitSource<'_>,
        width: usize,
        privacy: PrivacyMode,
    ) -> std::result::Result<Box<dyn spliff_prover::stage1::DigitsHandle + '_>, ProveError> {
        self.try_shared(|engine| engine.resident_digits(digits, width, privacy))
    }

    fn radix4_blocks(
        &self,
        key: &[[u64; 128]],
        digits: &[i8],
        privacy: PrivacyMode,
    ) -> Result<Vec<spliff_prover::stage1::BlockSpectrum>, ProveError> {
        self.try_shared(|engine| engine.radix4_blocks(key, digits, privacy))
    }

    fn radix4_tail(
        &self,
        input: &spliff_prover::stage1::Radix4Tail<'_>,
        bind: &mut spliff_prover::stage1::Radix4Bind<'_>,
    ) -> Result<spliff_core::E4, ProveError> {
        self.try_shared(|engine| engine.radix4_tail(input, bind))
    }

    fn resident_b4_fold<'a>(
        &'a self,
        s: &'a SrelBundle,
        layout: &'a FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> Result<Box<dyn ResidentFold + 'a>, ProveError> {
        self.start_fold(|e| e.resident_b4_fold(s, layout, streams, statement, privacy))
    }

    fn resident_fold<'a>(
        &'a self,
        s: &'a SrelBundle,
        layout: &'a FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> Result<Box<dyn ResidentFold + 'a>, ProveError> {
        self.start_fold(|e| e.resident_fold(s, layout, streams, statement, privacy))
    }

    fn packed_b4(
        &self,
        layout: &FoldedLayout,
        words: &[u64],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        self.try_shared(|e| e.packed_b4(layout, words, privacy))
    }


    fn trace_table(
        &self,
        spec: &TableSpec,
        input: &dyn TableInputStream,
        privacy: PrivacyMode,
        sink: &mut spliff_prover::stage1::TraceSink<'_>,
    ) -> Result<(), ProveError> {
        let (pack, k) =
            spliff_core::b4::layout(spec.num_wires as usize).ok_or(ProveError::Unsupported)?;
        let height = (pack * k) as u64;
        let rows = input.total_rows();
        let panels = u32::try_from(rows.div_ceil(height)).map_err(|_| ProveError::Size)? as usize;
        // Bound the extra ordered copies regardless of table size. Native
        // engines can still combine consecutive panels in one submission.
        let stride = (spec.num_wires as usize * pack).div_ceil(256) * 8;
        let window = ((32 << 20) / (k * stride * 4)).clamp(1, 128);
        let shares = self.shares(panels.min(window).max(1));
        if shares.is_empty() {
            return Err(ProveError::Unsupported);
        }
        if shares.len() == 1 {
            return shares[0].0.trace_table(spec, input, privacy, sink);
        }
        for first in (0..panels).step_by(window) {
            let tail;
            let ranges = if panels - first >= window || first == 0 {
                &shares
            } else {
                tail = self.shares(panels - first);
                &tail
            };
            let parts = ranges
                .par_iter()
                .map(|(engine, range)| {
                    let start = (first + range.start) as u64 * height;
                    let view = Window {
                        input,
                        start,
                        rows: (rows - start).min(range.len() as u64 * height),
                    };
                    let mut remaining = view.rows as usize;
                    let mut blocks = vec![];
                    engine.trace_table(spec, &view, privacy, &mut |n, packing, w| {
                        if n == 0
                            || n > remaining
                            || packing != pack
                            || (n < remaining && !n.is_multiple_of(pack))
                            || w.len() != n.div_ceil(pack) * stride
                        {
                            return Err(ProveError::Layout);
                        }
                        remaining -= n;
                        blocks.push((n, Scratch(w.to_vec(), privacy)));
                        Ok(())
                    })?;
                    if remaining != 0 {
                        return Err(ProveError::Layout);
                    }
                    Ok(blocks)
                })
                .collect::<Result<Vec<_>, ProveError>>()?;
            for (n, w) in parts.into_iter().flatten() {
                sink(n, pack, &w)?;
            }
        }
        Ok(())
    }

    fn commit_binary_packed(
        &self,
        columns: &[Vec<u64>],
        width: usize,
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        if !(1..=128).contains(&columns.len()) || width == 0 {
            return Err(ProveError::Layout);
        }
        let shares = self.shares(columns.len().div_ceil(16));
        if shares.is_empty() {
            return Err(ProveError::Unsupported);
        }
        let commit = |(engine, r): (&dyn FusedTableEngine, Range<usize>)| {
            let part = &columns[r.start * 16..columns.len().min(r.end * 16)];
            let images = engine.commit_binary_packed(part, width, chunks, privacy)?;
            if images.len() != part.len() * spliff_core::b4::IMAGE {
                return Err(ProveError::Layout);
            }
            Ok(images)
        };
        if shares.len() == 1 {
            return commit(shares.into_iter().next().unwrap());
        }
        let parts = shares
            .into_par_iter()
            .map(commit)
            .collect::<Result<Vec<_>, ProveError>>()?;
        Ok(parts.into_iter().flatten().collect())
    }
    fn prove_table_fused(
        &self,
        idx: u16,
        spec: &TableSpec,
        input: &dyn TableInputStream,
        seed: &[u8; 32],
        mode: PrivacyMode,
    ) -> FoldedTableState {
        self.try_prove_table(idx, spec, input, seed, mode)
            .expect("composite Stage 1")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_and_simd_dispatch() {
        let mut fleet = CompositeEngine::new(0);
        assert!(!fleet.accelerated_b4());
        fleet.add(CpuEngine::scalar(), Duration::from_millis(1));
        assert!(!fleet.accelerated_b4());
        let native = CpuEngine::new();
        let simd = native.isa != crate::Isa::Scalar;
        assert_eq!(native.accelerated_b4(), simd);
        fleet.add(native, Duration::from_millis(2));
        assert_eq!(fleet.accelerated_b4(), simd);
    }

    #[test]
    fn shared_sessions_retry_only_unsupported_in_speed_order() {
        let mut fleet = CompositeEngine::new(0);
        fleet.add(CpuEngine::scalar(), Duration::from_millis(3));
        fleet.add(CpuEngine::scalar(), Duration::from_millis(1));
        fleet.add(CpuEngine::scalar(), Duration::from_millis(2));
        let mut seen = Vec::new();
        let result = fleet.try_shared(|e| {
            let index = fleet
                .workers
                .iter()
                .position(|w| std::ptr::addr_eq(w.backend.shared_engine().unwrap(), e))
                .unwrap();
            seen.push(index);
            match index {
                1 => Err(ProveError::Unsupported),
                2 => Err(ProveError::InvalidRow),
                _ => Ok(()),
            }
        });
        assert!(matches!(result, Err(ProveError::InvalidRow)));
        assert_eq!(seen, [1, 2]);
    }

    #[test]
    fn parallel_slow_workers_budget_against_aggregate_rate() {
        let count = 171usize;
        let device_us = 1380u64;
        let cpu_us = 35000u64;
        let workers = 22usize;
        let q = Queue {
            next: AtomicUsize::new(0),
            reduced: AtomicUsize::new(count),
            cancel: AtomicBool::new(false),
            count,
            window: 256,
            micros: (0..workers)
                .map(|id| AtomicU64::new(if id == 0 { device_us } else { cpu_us }))
                .collect(),
        };
        let mut ready_at = vec![0u64; workers];
        let mut retired = vec![false; workers];
        let mut panels_by = vec![0usize; workers];
        let mut finish_by = vec![0u64; workers];
        loop {
            let next_worker = (0..workers)
                .filter(|&id| !retired[id])
                .min_by_key(|&id| (ready_at[id], id));
            let Some(id) = next_worker else { break };
            let max = if id == 0 { 16 } else { 1 };
            if let Some(range) = q.claim(id, max) {
                let per = if id == 0 { device_us } else { cpu_us };
                let done = ready_at[id] + range.len() as u64 * per;
                ready_at[id] = done;
                finish_by[id] = done;
                panels_by[id] += range.len();
            } else {
                retired[id] = true;
            }
        }
        assert_eq!(panels_by.iter().sum::<usize>(), count);
        let cpu_panels: usize = panels_by[1..].iter().sum();
        assert!(cpu_panels >= 40, "expected active CPU help, got {cpu_panels}");
        let device_finish = finish_by[0];
        let max_cpu_finish = finish_by[1..].iter().copied().max().unwrap_or(0);
        let makespan = device_finish.max(max_cpu_finish);
        let device_alone = count as u64 * device_us;
        assert!(
            makespan * 4 < device_alone * 3,
            "makespan {makespan} not below 0.75x device alone {device_alone}"
        );
        assert!(
            max_cpu_finish <= device_finish,
            "slow worker finished at {max_cpu_finish} after device at {device_finish}"
        );
    }

    #[test]
    fn slow_batches_count_live_peers_and_exclude_retired_ones() {
        let q = Queue {
            next: AtomicUsize::new(1),
            reduced: AtomicUsize::new(1),
            cancel: AtomicBool::new(false),
            count: 121,
            window: 128,
            micros: [1000, 10000, 15000, u64::MAX].map(AtomicU64::new).into(),
        };
        assert_eq!(q.claim(1, 32), Some(1..11));
        assert_eq!(q.claim(2, 32), Some(11..17));
        assert_eq!(q.claim(0, 128), Some(17..121));
    }

    #[test]
    fn guard_checks_the_entire_range_and_retires_at_the_tail() {
        // With aggregate-rate budgeting, a 40 ms worker takes a panel while
        // the remaining 14 * 3 ms >= 40 ms (42 >= 40), and retires at 14 left
        // since 13 * 3 ms = 39 ms < 40 ms.
        let q = Queue {
            next: AtomicUsize::new(49),
            reduced: AtomicUsize::new(49),
            cancel: AtomicBool::new(false),
            count: 64,
            window: 64,
            micros: vec![AtomicU64::new(3000), AtomicU64::new(40000)],
        };
        assert_eq!(q.claim(1, 8), Some(49..50));
        assert_eq!(q.claim(1, 8), None);
        assert_eq!(q.next.load(Relaxed), 50);
        assert_eq!(q.claim(0, 32), Some(50..64));
        assert_eq!(q.claim(0, 1), None);
    }
}
