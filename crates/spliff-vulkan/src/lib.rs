//! Runtime-loaded Vulkan 1.3 compute for RDNA. No link-time driver or SDK dependency.
#![cfg(not(target_family = "wasm"))]

mod device;
mod digest;
mod panel;
mod range;
mod resident;
#[cfg(test)]
mod tests;
mod trace;
mod w0;

use device::Gpu;
pub use device::VulkanDeviceInfo;
pub use panel::schedule;
use panel::{Binding, Plan};
use rayon::prelude::*;
use spliff_core::{PrivacyMode, TableSpec};
use spliff_cpu::{
    composite::{Batch, Lane, PanelWorker},
    panel::{key, Panel, Session},
};
use spliff_prover::{EngineTelemetry, FoldedTableState, FusedTableEngine, TableInputStream};
use std::{sync::Mutex, time::Instant};
use trace::Program;

pub struct VulkanRdnaEngine {
    gpu: Mutex<Gpu>,
    device_name: String,
}

impl VulkanRdnaEngine {
    pub fn try_new() -> Result<Self, String> {
        Self::with_device_index(0)
    }

    /// Compatible physical GPUs in selection order. Index zero prefers a
    /// discrete card. Enumeration does not allocate arenas or open queues.
    pub fn available_devices() -> Result<Vec<VulkanDeviceInfo>, String> {
        Gpu::available_devices()
    }

    /// Open a private queue and arenas on a device from `available_devices`.
    pub fn with_device_index(index: usize) -> Result<Self, String> {
        let gpu = Gpu::open(index)?;
        Ok(Self {
            device_name: gpu.name.clone(),
            gpu: Mutex::new(gpu),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn try_prove_table(
        &self,
        table_idx: u16,
        spec: &TableSpec,
        stream: &dyn TableInputStream,
        seed: &[u8; 32],
        privacy: PrivacyMode,
    ) -> Result<FoldedTableState, String> {
        let start = Instant::now();
        let rows = stream.total_rows();
        if rows == 0 || !(2..=panel::MAX_WIDTH).contains(&spec.num_wires) {
            return Err("unsupported Vulkan table shape".into());
        }
        let pack = (65536 / spec.num_wires).clamp(1, 64);
        if rows.div_ceil(u64::from(pack)) > i32::MAX as u64 / 127 {
            return Err("table exceeds signed fold capacity".into());
        }
        if spec.constraints.iter().any(|r| {
            r.mul_pair
                .is_some_and(|(u, v)| u >= spec.num_wires || v >= spec.num_wires)
        }) {
            return Err("invalid nonlinear indices".into());
        }
        let program = Program::new(spec)?;
        let s = Session::new(spec, rows, seed, privacy);
        let mut plan = make_plan(&s, program)?;
        let mut digest = digest::Digest::new(*seed);
        let mut telemetry = EngineTelemetry {
            device_name: self.name(),
            total_witness_bits: rows * spec.num_wires as u64,
            ..Default::default()
        };
        let m = s.pack * spec.num_wires as usize;
        let mut folded = None;
        let gpu = device::Lease::new(&self.gpu)?;

        for first in (0..s.count).step_by(plan.batch_size) {
            let end = (first + plan.batch_size).min(s.count);
            let panels: Vec<_> = (first..end).map(|i| s.panel(i)).collect();
            let (_, mut hints) = prepare(&s, stream, &panels, true);
            let jobs: Vec<_> = panels
                .iter()
                .map(|p| (p.rows as u32, s.beta(p.index)))
                .collect();
            let run = plan.run(
                &gpu,
                &hints,
                &jobs,
                first == 0,
                Binding::Transcript(&mut digest, end == s.count),
            );
            device::wipe_host(&mut hints);
            let (ms, out) = run?;
            if end == s.count {
                folded = Some(panel::unpack(&out, m));
            }
            telemetry.trace_ms += ms[0];
            for p in &panels {
                // Model cold ingress and one write/read of the packed W ring.
                // This witness metric excludes intermediate NTT, key,
                // and cone traffic. It is not a DRAM counter.
                let ingress =
                    (spec.num_hints + spec.public_ties) as u64 * p.rows.div_ceil(32) as u64 * 4;
                let ring_bytes = p.cols as u64 * s.stride as u64 * 4;
                telemetry.estimated_dram_bytes_moved += ingress + 2 * ring_bytes;
            }
        }
        let (folded_z, folded_b4_cm) = folded.ok_or("empty Vulkan table")?;
        telemetry.stage1_fused_ms = start.elapsed().as_secs_f64() * 1e3;
        telemetry.assert_no_reread_regression();
        Ok(FoldedTableState {
            table_idx,
            active_rows: rows,
            pack_rows: s.pack as u16,
            num_panels: s.count as u32,
            folded_z,
            folded_b4_cm,
            panel_commitments_digest: digest.finish(),
            link_eval_claims: Vec::new(),
            telemetry,
        })
    }
}

impl FusedTableEngine for VulkanRdnaEngine {
    fn accelerated_b4(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "spliff-vulkan-rdna"
    }

    fn b4_range_tree(
        &self,
        digits: &[i16],
        start: usize,
        counts: &[i64],
        pole: spliff_core::E4,
    ) -> resident::Proof<Box<dyn spliff_prover::stage1::RangeTree + '_>> {
        range::build(self, digits, start, counts, pole)
    }

    fn packed_b4(
        &self,
        fl: &spliff_prover::stage1::FoldedLayout,
        words: &[u64],
        _: PrivacyMode,
    ) -> resident::Proof<Vec<u32>> {
        resident::packed(self, fl, words)
    }

    fn resident_b4_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a spliff_prover::stage1::FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> resident::Proof<Box<dyn spliff_prover::stage1::ResidentFold + 'a>> {
        resident::trace(self, s, fl, streams, statement, privacy, true)
    }

    fn resident_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a spliff_prover::stage1::FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> resident::Proof<Box<dyn spliff_prover::stage1::ResidentFold + 'a>> {
        resident::trace(self, s, fl, streams, statement, privacy, false)
    }

    fn trace_table(
        &self,
        spec: &TableSpec,
        input: &dyn TableInputStream,
        privacy: PrivacyMode,
        sink: &mut spliff_prover::stage1::TraceSink<'_>,
    ) -> Result<(), spliff_prover::ProveError> {
        use spliff_prover::ProveError;
        let program = Program::new(spec).map_err(|_| ProveError::Unsupported)?;
        let s = Session::for_trace(spec, input.total_rows(), privacy);
        let mut plan = Plan::new(program, s.capacity as u32, s.pack as u32, &[], &[], &[])
            .map_err(|_| ProveError::Unsupported)?;
        let gpu = device::Lease::new(&self.gpu).map_err(|_| ProveError::Layout)?;
        for first in (0..s.count).step_by(plan.batch_size) {
            let panels: Vec<_> = (first..s.count.min(first + plan.batch_size))
                .map(|i| s.panel(i))
                .collect();
            let (n, mut hints) = prepare(&s, input, &panels, true);
            let w = plan.trace_only(&gpu, &hints, n);
            device::wipe_host(&mut hints);
            let w = w.map_err(|_| ProveError::Layout)?;
            sink(
                n as usize,
                s.pack,
                &w[..(n as usize).div_ceil(s.pack) * s.stride],
            )?;
        }
        Ok(())
    }
    fn commit_binary_packed(
        &self,
        columns: &[Vec<u64>],
        width: usize,
        chunks: &[spliff_core::OneHotChunkSpec],
        _: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        use spliff_prover::ProveError;
        let gpu = device::Lease::new(&self.gpu).map_err(|_| ProveError::Layout)?;
        spliff_cpu::global::commit_packed(columns, width, chunks, |t| {
            panel::binary_tile(&gpu, t).map_err(|_| ProveError::Layout)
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
        self.try_prove_table(table_idx, spec, inputs, fold_seed, privacy)
            .expect("Vulkan panel reduction")
    }
}

fn make_plan(s: &Session, program: Program<'_>) -> Result<Plan, String> {
    let (positive, negative) = s.j.split_at(s.j.len() / 2);
    Plan::new(
        program,
        s.capacity as u32,
        s.pack as u32,
        &key(s.stride / 8),
        positive,
        negative,
    )
}
fn prepare(
    s: &Session,
    stream: &dyn TableInputStream,
    panels: &[Panel],
    parallel: bool,
) -> (u32, Vec<u32>) {
    let stride = s.capacity * s.pack / 32;
    let words = stride * (s.spec.num_hints + s.spec.public_ties) as usize;
    let rows = panels.iter().map(|p| p.rows as u32).sum();
    let mut hints = vec![0; words * panels.len()];
    let fill = |(dst, p): (&mut [u32], &Panel)| {
        let src = s.read_batch(stream, p.start, p.rows);
        for (x, y) in src
            .chunks_exact(p.rows.div_ceil(32))
            .zip(dst.chunks_exact_mut(stride))
        {
            y[..x.len()].copy_from_slice(x);
        }
    };
    if words == 0 {
        for p in panels {
            fill((&mut [], p));
        }
    } else if parallel {
        hints.par_chunks_mut(words).zip(panels).for_each(fill);
    } else {
        hints.chunks_mut(words).zip(panels).for_each(fill);
    }
    (rows, hints)
}

impl PanelWorker for VulkanRdnaEngine {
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
        let mut plan = make_plan(s, Program::new(s.spec)?)?;
        let gpu = device::Lease::new(&self.gpu)?;
        lane.process(plan.batch_size, |r| {
            let panels: Vec<_> = r.clone().map(|i| s.panel(i)).collect();
            let mut digest = digest::Digest::range(s.seed, r.start)?;
            let (_, mut hints) = prepare(s, input, &panels, false);
            let jobs: Vec<_> = panels
                .iter()
                .map(|p| (p.rows as u32, s.beta(p.index)))
                .collect();
            let run = plan.run(
                &gpu,
                &hints,
                &jobs,
                true,
                Binding::Transcript(&mut digest, true),
            );
            device::wipe_host(&mut hints);
            let (ms, result) = run?;
            let trace_ms = ms[0];
            let (z, cm) = panel::unpack(&result, s.pack * s.spec.num_wires as usize);
            Ok(Batch {
                fragments: digest.into_fragments(),
                z,
                cm,
                trace_ms,
            })
        })
    }
}
