//! Streaming stage-one execution. ISA selection occurs outside the inner
//! loops. Each worker keeps its witness buffers from one panel to the next.
//! Only reductions leave the worker and these are consumed in row order.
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

#[derive(Default)]
struct PanelScratch {
    trace: trace::TraceScratch,
    selectors: b4::Selectors,
    counts: Vec<u32>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    projection: accelerate::ProjectionScratch,
}

// A stream or sink may re-enter this engine (including via Rayon). Give
// nested work independent storage without disturbing the outer borrow.
fn with_scratch<T>(run: impl FnOnce(&mut PanelScratch, &mut Panel, &mut Products) -> T) -> T {
    thread_local! {
        static WORKER: RefCell<(PanelScratch, Panel, Products)> = RefCell::default();
    }
    WORKER.with(|worker| {
        let Ok(mut borrowed) = worker.try_borrow_mut() else {
            return run(
                &mut PanelScratch::default(),
                &mut Panel::default(),
                &mut Products::default(),
            );
        };
        let (scratch, panel, products) = &mut *borrowed;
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
        with_scratch(|scratch, _, _| self.compute(s, p, stream, scratch, &mut products));
        products
    }

    fn batch(&self, s: &Session, index: usize, stream: &dyn TableInputStream, batch: &mut Batch) {
        with_scratch(|scratch, p, products| {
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
        products.trace_ms = start.elapsed().as_secs_f64() * 1e3;
        if v.is_empty() {
            products.gram.clear();
            products.gram.resize(p.cols * p.cols, 0);
        } else {
            product::counts_into(self.isa, v, v, s.vstride, &mut products.gram);
        }
        let y = &mut products.bin1;
        if !s.hot.chunks.is_empty() {
            scratch.selectors.decode(w, &s.hot, &mut scratch.counts);
        }
        match self.isa {
            #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
            Isa::Neon => s.projection().project_into(w, &mut scratch.projection, y),
            _ => {
                let (diff, neg, bias) = s.signed_j();
                product::signed_counts_into(self.isa, diff, neg, bias, w, s.stride, y);
            }
        }
        s.plan
            .commit_into(self.isa, w, s.stride, &p.active, &mut products.cm);
        s.bind(p, &products.cm, &products.gram, y);
        product::fold_into(self.isa, w, s.stride, &p.alpha, &mut products.z);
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
        _: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        global::packed(self, layout, words)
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
        spliff_core::b4::layout(spec.num_wires as usize)
            .ok_or(spliff_prover::ProveError::Unsupported)?;
        let s = Session::for_trace(spec, inputs.total_rows(), privacy);
        if s.count <= 1 {
            pin_current_rayon_worker();
            return with_scratch(|scratch, p, _| {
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
            || (0usize, Vec::<u32>::new()),
            |index, (rows, buf)| {
                with_scratch(|scratch, p, _| {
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
        _: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        global::commit_packed(columns, width, chunks, |t| Ok(self.commit_tile(t)))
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
        let mut fold = Reduction::new(&s, table_idx, self.name());
        schedule::run(
            s.count,
            || Batch::buffer(s.stride * 32),
            |index, slot| self.batch(&s, index, inputs, slot),
            |index, slot| fold.push_single(&s, index, slot),
        );
        fold.finish(&s, begin.elapsed().as_secs_f64() * 1e3)
    }
}

#[cfg(test)]
mod tests;
