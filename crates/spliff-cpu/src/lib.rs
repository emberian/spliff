//! Streaming stage-one execution. ISA selection occurs outside the inner
//! loops. Each worker keeps its witness buffers from one panel to the next.
//! Reductions and trace callbacks are delivered in row order.
mod affinity;
mod isa;
mod schedule;
mod topology;
pub use affinity::{pin_current_rayon_worker, pin_rayon_pool};
use isa::Isa;
pub use topology::{performance_core_count, physical_core_count};
#[cfg(target_os = "macos")]
pub mod accelerate;
pub mod b4;
pub mod composite;
pub mod cone;
pub mod freivalds;
pub mod global;
pub mod panel;
mod product;
mod trace;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod xdna2;
use composite::Batch;
use panel::{Panel, Products, Reduction, Session};
use spliff_core::{PrivacyMode, TableSpec};
use spliff_prover::{FoldedTableState, FusedTableEngine, TableInputStream};
use std::cell::RefCell;
use std::time::Instant;
use zeroize::Zeroize;

// Slots can leave a worker via the ordered queue, including on cancellation.
// Carry their owner's policy with them until the final drop.
struct Scratch<T: Zeroize>(T, PrivacyMode);

impl<T: Zeroize> std::ops::Deref for Scratch<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Zeroize> std::ops::DerefMut for Scratch<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Zeroize> Drop for Scratch<T> {
    fn drop(&mut self) {
        if self.1 == PrivacyMode::ZkConstantTime {
            self.0.zeroize();
        }
    }
}

#[derive(Default)]
struct PanelScratch {
    trace: trace::TraceScratch,
    packed: Vec<u32>,
    selected: Vec<(usize, usize)>,
    partial: Vec<i32>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    projection: accelerate::ProjectionScratch,
}

// SIMD vectors and B4 rings need no per-element drop. Clear the length
// first so the wipe also covers any unused tail from a larger batch.
fn wipe<T: Copy>(buf: &mut Vec<T>) {
    buf.clear();
    buf.spare_capacity_mut().zeroize();
}

// A stream or sink may re-enter this engine (including via Rayon). Give
// nested work independent storage without disturbing the outer borrow.
fn with_scratch<T>(
    privacy: PrivacyMode,
    run: impl FnOnce(&mut PanelScratch, &mut Panel, &mut Products) -> T,
) -> T {
    type Worker = (PanelScratch, Panel, Products);
    thread_local! {
        static WORKER: RefCell<Worker> = RefCell::default();
    }
    // A pool thread can outlive many unrelated proving sessions.
    struct Lease<'a>(&'a mut Worker, PrivacyMode);
    impl Drop for Lease<'_> {
        fn drop(&mut self) {
            if self.1 != PrivacyMode::ZkConstantTime {
                return;
            }
            let (scratch, panel, products) = &mut *self.0;
            scratch.trace.scrub();
            wipe(&mut scratch.packed);
            wipe(&mut scratch.selected);
            wipe(&mut scratch.partial);
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            scratch.projection.zeroize();
            wipe(&mut panel.alpha);
            panel.root.zeroize();
            wipe(&mut products.cm);
            wipe(&mut products.gram);
            wipe(&mut products.bin1);
            wipe(&mut products.z);
        }
    }
    WORKER.with(|worker| {
        let mut borrowed = worker.try_borrow_mut().ok();
        let mut nested;
        let lease = match borrowed.as_deref_mut() {
            Some(worker) => Lease(worker, privacy),
            None => {
                nested = Worker::default();
                Lease(&mut nested, privacy)
            }
        };
        let (scratch, panel, products) = &mut *lease.0;
        run(scratch, panel, products)
    })
}

pub struct CpuEngine {
    isa: Isa,
}

impl CpuEngine {
    pub fn new() -> Self {
        pin_rayon_pool();
        Self { isa: Isa::detect() }
    }
    pub fn scalar() -> Self {
        pin_rayon_pool();
        Self { isa: Isa::Scalar }
    }

    /// One independent CPU job. A heterogeneous scheduler can use this
    /// with its existing session and merge reductions in canonical order.
    pub fn execute_panel(
        &self,
        s: &Session,
        index: usize,
        stream: &dyn TableInputStream,
    ) -> (Panel, Products) {
        let mut p = s.panel(index);
        let products = self.panel(s, &mut p, stream);
        (p, products)
    }

    fn panel(&self, s: &Session, p: &mut Panel, stream: &dyn TableInputStream) -> Products {
        pin_current_rayon_worker();
        let mut products = Products::default();
        with_scratch(s.privacy, |scratch, _, _| {
            self.compute(s, p, stream, scratch, &mut products)
        });
        products
    }

    fn batch(&self, s: &Session, index: usize, stream: &dyn TableInputStream, batch: &mut Batch) {
        with_scratch(s.privacy, |scratch, p, products| {
            s.prepare(index, p);
            // Write z directly into the slot's allocation. set_single hands
            // it back and leaves the much larger raw products on this worker.
            std::mem::swap(&mut products.z, &mut batch.z);
            self.compute(s, p, stream, scratch, products);
            batch.set_single(s, p, products);
        });
    }

    fn compute(
        &self,
        s: &Session,
        p: &mut Panel,
        stream: &dyn TableInputStream,
        scratch: &mut PanelScratch,
        products: &mut Products,
    ) {
        let start = Instant::now();
        let (w, v) = trace::render_into(self.isa, s, p, stream, true, &mut scratch.trace);
        let structural = s.privacy == PrivacyMode::ZkStructuralZeroSkip;
        let compact = s.compact.as_ref().filter(|_| structural);
        scratch.selected.clear();
        if compact.is_some_and(|plan| plan.gather) {
            b4::visit_selectors(s.spec, w, s.stride, s.pack, Some(p.rows), |col, bit| {
                scratch.selected.push((col, bit));
            });
        } else {
            b4::check_selectors(s.spec, w, s.stride, s.pack, Some(p.rows));
        }
        products.trace_ms = start.elapsed().as_secs_f64() * 1e3;
        let words = if structural { &s.gram_words[..] } else { &[] };
        product::gram_into(
            self.isa,
            v,
            s.vstride,
            words,
            &mut scratch.packed,
            &mut products.gram,
        );
        let y = &mut products.bin1;
        match (self.isa, compact) {
            (_, Some(plan)) => {
                plan.project(self.isa, &s.j, w, &scratch.selected, &mut scratch.packed, y)
            }
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            (isa, None) if isa.use_accelerate() => {
                s.projection().project_into(w, &mut scratch.projection, y)
            }
            _ => {
                let (diff, neg, bias) = s.signed_j();
                product::signed_counts_into(self.isa, diff, neg, bias, w, s.stride, y);
            }
        }
        s.plan
            .commit_into(self.isa, w, s.stride, &p.active, &mut products.cm, s.privacy);
        s.bind(p, &products.cm, &products.gram, y);
        if let Some(plan) = compact {
            products.z.resize(s.stride * 32, 0);
            plan.fold(
                self.isa,
                &scratch.packed,
                &scratch.selected,
                &p.alpha,
                &mut scratch.partial,
                &mut products.z,
            );
        } else {
            product::fold_into(self.isa, w, s.stride, &p.alpha, &mut products.z);
        }
    }
}
impl Default for CpuEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FusedTableEngine for CpuEngine {
    fn accelerated_b4(&self) -> bool {
        self.isa != Isa::Scalar
    }

    fn packed_b4(
        &self,
        layout: &spliff_prover::stage1::FoldedLayout,
        words: &[u64],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        global::packed(self, layout, words, privacy)
    }

    fn name(&self) -> &'static str {
        self.isa.name()
    }

    fn trace_table(
        &self,
        spec: &TableSpec,
        inputs: &dyn TableInputStream,
        privacy: PrivacyMode,
        sink: &mut spliff_prover::stage1::TraceSink<'_>,
    ) -> Result<(), spliff_prover::ProveError> {
        let (pack, capacity) = spliff_core::b4::layout(spec.num_wires as usize)
            .ok_or(spliff_prover::ProveError::Unsupported)?;
        let rows = inputs.total_rows();
        if rows.div_ceil((pack * capacity) as u64) > u32::MAX as u64 {
            return Err(spliff_prover::ProveError::Size);
        }
        if !spec.check_schedule() {
            return Err(spliff_prover::ProveError::InvalidRow);
        }
        let s = Session::for_cpu_trace(spec, rows, privacy);
        if s.count <= 1 {
            pin_current_rayon_worker();
            return with_scratch(s.privacy, |scratch, p, _| {
                if s.count == 1 {
                    s.prepare(0, p);
                    let (w, _) =
                        trace::render_into(self.isa, &s, p, inputs, false, &mut scratch.trace);
                    sink(p.rows, s.pack, w)?;
                }
                Ok(())
            });
        }
        schedule::try_run(
            s.count,
            || (0usize, Scratch(Vec::<u32>::new(), privacy)),
            |index, (rows, buf)| {
                with_scratch(s.privacy, |scratch, p, _| {
                    s.prepare(index, p);
                    // Swap the slot buffer into scratch so rendering writes directly
                    // into the slot without an extra copy.
                    std::mem::swap(&mut scratch.trace.w_buf, buf);
                    let _ = trace::render_into(self.isa, &s, p, inputs, false, &mut scratch.trace);
                    std::mem::swap(&mut scratch.trace.w_buf, buf);
                    *rows = p.rows;
                });
            },
            |_, (rows, w)| sink(*rows, s.pack, w),
        )
    }
    fn commit_binary_packed(
        &self,
        columns: &[Vec<u64>],
        width: usize,
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        global::commit_packed_with_privacy(columns, width, chunks, privacy, |t| {
            Ok(self.commit_validated_tile(t, privacy))
        })
    }
    fn prove_table_fused(
        &self,
        table_idx: u16,
        spec: &TableSpec,
        inputs: &dyn TableInputStream,
        fold_seed: &[u8; 32],
        privacy: PrivacyMode,
    ) -> FoldedTableState {
        let begin = Instant::now();
        let s = Session::new(spec, inputs.total_rows(), fold_seed, privacy);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.isa.use_accelerate() && s.count > 0 && s.compact.is_none() {
            s.prepare_projection();
        }
        let mut fold = Reduction::new(&s, table_idx, self.name());
        let mut run = || {
            schedule::run(
                s.count,
                || Scratch(Batch::buffer(s.stride * 32), privacy),
                |index, slot| self.batch(&s, index, inputs, slot),
                |index, slot| fold.push_single(&s, index, slot),
            );
        };
        // The ordered consumer also computes panels. Run it on a placed
        // worker so a serial caller cannot compete with one of the other
        // producers on the same core while a pool thread sits idle.
        if s.count > 1
            && rayon::current_num_threads() > 1
            && rayon::current_thread_index().is_none()
        {
            rayon::scope(|_| run());
        } else {
            run();
        }
        fold.finish(&s, begin.elapsed().as_secs_f64() * 1e3)
    }
}

#[cfg(test)]
mod tests;
