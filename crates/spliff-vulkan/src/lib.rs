//! Runtime-loaded Vulkan 1.3 compute for RDNA. No link-time driver or SDK dependency.
#![cfg(not(target_family = "wasm"))]

mod device;
mod digest;
mod digits;
mod panel;
mod quotient;
mod radix4;
mod resident;
#[cfg(test)]
mod tests;
mod trace;
mod w0;

use device::Gpu;
pub use device::VulkanDeviceInfo;
pub use panel::schedule;
use panel::{Binding, Plan};
use spliff_core::{b4, PrivacyMode, TableSpec};
use spliff_cpu::{
    composite::{Batch, Lane, PanelWorker},
    panel::{key, panel_beta, replay_masks, Session},
};
use spliff_prover::{EngineTelemetry, FoldedTableState, FusedTableEngine, TableInputStream};
use std::{sync::Mutex, time::Instant};
use trace::Program;

pub struct VulkanRdnaEngine {
    gpu: Mutex<Gpu>,
    device_name: String,
    #[cfg(feature = "spliff-apps")]
    index: usize,
    #[cfg(feature = "spliff-apps")]
    linear: Mutex<Option<device::qwen4::Linear>>,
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
            #[cfg(feature = "spliff-apps")]
            index,
            #[cfg(feature = "spliff-apps")]
            linear: Mutex::new(None),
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
        let width = spec.num_wires as usize;
        let (pack, k) = b4::layout(width).ok_or("unsupported Vulkan table shape")?;
        if rows == 0 || rows.div_ceil(pack as u64) > i32::MAX as u64 / 127 {
            return Err("invalid row count for signed fold".into());
        }
        let program = Program::new(spec)?;
        let m = pack * width;
        let stride = m.div_ceil(256) * 8;
        let count = rows.div_ceil((pack * k) as u64) as usize;
        // The dispatch shape is public. Each wave decides locally whether
        // the selected privacy mode permits skipping its transform.
        let mut plan = make_plan(program, k, pack, &replay_masks(seed, stride))?;
        let mut digest = digest::Digest::new(*seed);
        let mut telemetry = EngineTelemetry {
            device_name: self.name(),
            total_witness_bits: rows * spec.num_wires as u64,
            ..Default::default()
        };
        let mut folded = None;
        let mut gpu = device::Lease::new(&self.gpu, privacy)?;

        for first in (0..count).step_by(plan.batch_size) {
            let end = (first + plan.batch_size).min(count);
            let (batch, jobs) = replay_batch(spec, stream, rows, seed, pack * k, first..end);
            plan.prepare(&mut gpu, batch, true)
                .map_err(|e| format!("{e:?}"))?;
            let (ms, out) = plan.run(
                &mut gpu,
                &jobs,
                first == 0,
                Binding::Transcript(&mut digest, end == count),
            )?;
            if end == count {
                folded = Some(panel::unpack(out, m));
            }
            telemetry.trace_ms += ms[0];
            for &(n, _) in &jobs {
                // Model cold ingress and one write/read of the packed W ring.
                let ingress =
                    u64::from(spec.num_hints + spec.public_ties) * u64::from(n.div_ceil(32)) * 4;
                let ring_bytes = (n as usize).div_ceil(pack) as u64 * stride as u64 * 4;
                telemetry.estimated_dram_bytes_moved += ingress + 2 * ring_bytes;
            }
        }
        let (folded_z, folded_b4_cm) = folded.ok_or("empty Vulkan table")?;
        telemetry.stage1_fused_ms = start.elapsed().as_secs_f64() * 1e3;
        telemetry.assert_no_reread_regression();
        Ok(FoldedTableState {
            table_idx,
            active_rows: rows,
            pack_rows: pack as u16,
            num_panels: count as u32,
            folded_z,
            folded_b4_cm,
            panel_commitments_digest: digest.finish(),
            link_eval_claims: Vec::new(),
            telemetry,
        })
    }
}

impl FusedTableEngine for VulkanRdnaEngine {
    #[cfg(feature = "spliff-apps")]
    fn project_i16(
        &self,
        w: &[i16],
        r: &[spliff_core::E4],
    ) -> resident::Proof<Vec<spliff_core::E4>> {
        let cols = w
            .len()
            .checked_div(r.len())
            .ok_or(spliff_prover::ProveError::Layout)?;
        self.projection(cols, r, Some(w), None)
    }

    #[cfg(feature = "spliff-apps")]
    fn project_cached_i16(
        &self,
        name: &str,
        first: usize,
        cols: usize,
        r: &[spliff_core::E4],
    ) -> resident::Proof<Vec<spliff_core::E4>> {
        self.projection(cols, r, None, Some((name, first)))
    }

    #[cfg(feature = "spliff-apps")]
    fn dominance_raw(
        &self,
        raw: &[i64],
        shifts: &[u8],
        winner: usize,
        score: i32,
    ) -> resident::Proof<Vec<i64>> {
        self.margins(raw, shifts, winner, score)
    }

    fn accelerated_b4(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "spliff-vulkan-rdna"
    }

    fn resident_digits(
        &self,
        source: spliff_prover::stage1::DigitSource<'_>,
        width: usize,
        privacy: PrivacyMode,
    ) -> resident::Proof<Box<dyn spliff_prover::stage1::DigitsHandle + '_>> {
        digits::upload(self, source, width, privacy)
    }

    fn radix4_blocks(
        &self,
        key: &[[u64; 128]],
        digits: &[i8],
        privacy: PrivacyMode,
    ) -> resident::Proof<Vec<spliff_prover::stage1::BlockSpectrum>> {
        w0::blocks(self, key, digits, privacy)
    }

    fn radix4_tail(
        &self,
        input: &spliff_prover::stage1::Radix4Tail<'_>,
        bind: &mut spliff_prover::stage1::Radix4Bind<'_>,
    ) -> resident::Proof<spliff_core::E4> {
        radix4::run(self, input, bind)
    }

    fn packed_b4(
        &self,
        fl: &spliff_prover::stage1::FoldedLayout,
        words: &[u64],
        privacy: PrivacyMode,
    ) -> resident::Proof<Vec<u32>> {
        resident::packed(self, fl, words, privacy)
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
        let width = spec.num_wires as usize;
        let (pack, k) = b4::layout(width).ok_or(ProveError::Unsupported)?;
        let height = pack * k;
        let stride = (pack * width).div_ceil(256) * 8;
        let total = input.total_rows();
        let count = u32::try_from(total.div_ceil(height as u64)).map_err(|_| ProveError::Layout)?;
        let program = Program::new(spec).map_err(|_| ProveError::Unsupported)?;
        let mut plan = Plan::new(program, k as u32, pack as u32, &[], &[], &[])
            .map_err(|_| ProveError::Unsupported)?;
        let mut gpu = device::Lease::new(&self.gpu, privacy).map_err(resident::failure)?;
        for first in (0..count as usize).step_by(plan.batch_size) {
            let start = first as u64 * height as u64;
            let rows = (total - start).min((height * plan.batch_size) as u64) as usize;
            let batch = trace::Inputs {
                spec,
                stream: input,
                start,
                rows,
                statement: None,
            };
            plan.prepare(&mut gpu, batch, true)?;
            let w = plan
                .trace_only(&mut gpu, rows as u32)
                .map_err(resident::failure)?;
            for (i, panel) in w.chunks_exact(k * stride).enumerate() {
                let n = height.min(rows - i * height);
                sink(n, pack, &panel[..n.div_ceil(pack) * stride])?;
            }
        }
        Ok(())
    }
    fn commit_binary(
        &self,
        columns: &[Vec<u8>],
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> resident::Proof<Vec<u32>> {
        let mut gpu = device::Lease::new(&self.gpu, privacy).map_err(resident::failure)?;
        spliff_cpu::global::commit_with_privacy(columns, chunks, privacy, |t| {
            panel::binary_tile(&mut gpu, t).map_err(resident::failure)
        })
    }
    fn commit_binary_packed(
        &self,
        columns: &[Vec<u64>],
        width: usize,
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        let mut gpu = device::Lease::new(&self.gpu, privacy).map_err(resident::failure)?;
        spliff_cpu::global::commit_packed_with_privacy(columns, width, chunks, privacy, |t| {
            panel::binary_tile(&mut gpu, t).map_err(resident::failure)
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

fn make_plan(program: Program<'_>, k: usize, pack: usize, masks: &[u32]) -> Result<Plan, String> {
    let (positive, negative) = masks.split_at(masks.len() / 2);
    let rings = (pack * program.spec.num_wires as usize).div_ceil(256);
    Plan::new(program, k as u32, pack as u32, &key(rings), positive, negative)
}

fn replay_batch<'a>(
    spec: &'a TableSpec,
    stream: &'a dyn TableInputStream,
    total: u64,
    seed: &[u8; 32],
    height: usize,
    range: std::ops::Range<usize>,
) -> (trace::Inputs<'a>, Vec<(u32, i32)>) {
    let start = range.start as u64 * height as u64;
    let rows = (total - start).min((range.len() * height) as u64) as usize;
    let jobs = range
        .enumerate()
        .map(|(i, index)| (height.min(rows - i * height) as u32, panel_beta(seed, index)))
        .collect();
    let inputs = trace::Inputs {
        spec,
        stream,
        start,
        rows,
        statement: None,
    };
    (inputs, jobs)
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
        let mut plan = make_plan(Program::new(s.spec)?, s.capacity, s.pack, &s.j)?;
        let mut gpu = device::Lease::new(&self.gpu, s.privacy)?;
        lane.process(plan.batch_size, |r| {
            let mut digest = digest::Digest::range(s.seed, r.start)?;
            let (batch, jobs) = replay_batch(s.spec, input, s.rows, &s.seed, s.capacity * s.pack, r);
            let rows = batch.rows;
            plan.prepare(&mut gpu, batch, false)
                .map_err(|e| format!("{e:?}"))?;
            s.record_batch(rows);
            let (ms, result) = plan.run(
                &mut gpu,
                &jobs,
                true,
                Binding::Transcript(&mut digest, true),
            )?;
            let trace_ms = ms[0];
            let (z, cm) = panel::unpack(result, s.pack * s.spec.num_wires as usize);
            Ok(Batch {
                fragments: digest.into_fragments(),
                z,
                cm,
                trace_ms,
            })
        })
    }
}
