//! Ampere Stage 1. No CUDA runtime or SDK is linked into the host binary.
//! A session binds its primary context on the calling thread, reuses a 32 MiB
//! witness arena, and serializes its public API through one mutex.
mod driver;
mod plan;
mod session;
#[cfg(test)]
mod tests;

use driver::Result;
use plan::{Plan, Work, KEY_TILE_BITS, PROJECTIONS};
#[cfg(feature = "spliff-apps")]
pub use session::moe::{IntegerMoe, MoeTimings};
pub use session::resident::dense::DenseDeviceRows;
pub use session::KernelTimes;
use session::Session;
use spliff_core::b4;
use spliff_core::{B4Ring, PrivacyMode, TableSpec};
use spliff_prover::{EngineTelemetry, FoldedTableState, FusedTableEngine, TableInputStream};
use std::sync::{Mutex, MutexGuard};

pub use b4::CompactHash;

#[derive(Clone, Copy)]
enum Source<'a> {
    Table(&'a TableSpec, &'a dyn TableInputStream),
    Compact(CompactHash, &'a [u32]),
}

pub struct CudaAmpereEngine {
    session: Mutex<Session>,
    // The projection can be drawn while a ResidentFold holds the main session.
    linear: Mutex<Option<session::qwen4::Linear>>,
}

fn draw(seed: &[u8; 32], label: &[u8], panel: usize) -> blake3::OutputReader {
    let mut h = blake3::Hasher::new_keyed(seed);
    h.update(label)
        .update(&(panel as u64).to_le_bytes())
        .finalize_xof()
}
fn beta(seed: &[u8; 32], index: usize) -> i32 {
    let mut coin = [0];
    draw(seed, b"spliff/beta", index).fill(&mut coin);
    if index == 0 || coin[0] & 1 == 0 {
        1
    } else {
        -1
    }
}

struct Scrub<'a> {
    // Field order keeps the CUDA context bound during `Drop::drop` and
    // restores it before releasing the session mutex.
    _ctx: driver::ContextGuard,
    gpu: MutexGuard<'a, Session>,
    dirty: bool,
}

impl<'a> Scrub<'a> {
    fn lock(engine: &'a CudaAmpereEngine) -> Result<Self> {
        let gpu = engine.session.lock().map_err(|_| "CUDA session poisoned")?;
        let _ctx = gpu.d.bind()?;
        Ok(Self {
            _ctx,
            gpu,
            dirty: false,
        })
    }

    fn begin(&mut self, privacy: PrivacyMode) -> Result<()> {
        self.gpu.begin()?;
        self.mark_dirty(privacy);
        Ok(())
    }

    fn mark_dirty(&mut self, privacy: PrivacyMode) {
        self.gpu.touch(privacy);
        self.dirty = true;
    }

    fn finish(mut self) -> Result<KernelTimes> {
        if std::mem::take(&mut self.dirty) {
            self.gpu.complete();
            self.gpu.scrub()?;
        }
        Ok(self.gpu.times)
    }
}

impl Drop for Scrub<'_> {
    fn drop(&mut self) {
        if self.dirty {
            if let Err(msg) = self.gpu.scrub() {
                eprintln!("CUDA session scrub failed: {msg}");
            }
        }
    }
}

impl CudaAmpereEngine {
    pub fn try_new() -> Result<Self> {
        let mut session = Session::new()?;
        session.load_key(&b4::key(KEY_TILE_BITS / 256))?;
        session.complete();
        Ok(Self {
            session: Mutex::new(session),
            linear: Mutex::new(None),
        })
    }

    pub fn last_times(&self) -> KernelTimes {
        self.session.lock().unwrap_or_else(|e| e.into_inner()).times
    }

    /// Fallible entry point for callers that can recover from a driver error.
    pub fn try_prove_table(
        &self,
        table_idx: u16,
        spec: &TableSpec,
        inputs: &dyn TableInputStream,
        seed: &[u8; 32],
        privacy: PrivacyMode,
    ) -> Result<FoldedTableState> {
        let width = spec.num_wires as usize;
        let (pack, k) = b4::layout(width).ok_or("wire count outside B4 layout")?;
        let plan = Plan::new(spec, pack, k, privacy)?;
        self.run(
            table_idx,
            Source::Table(spec, inputs),
            inputs.total_rows(),
            seed,
            plan,
        )
    }

    /// Direct Stage 1 only. SHA and BLAKE3 rows are eight chaining words
    /// followed by sixteen message words. SIMON and Keccak rows are native
    /// state words with the low 32 bits of each u64 first. The caller must
    /// supply the matching relation and closure to construct a receipt.
    pub fn compact_stage1(
        &self,
        hash: CompactHash,
        data: &[u32],
        seed: &[u8; 32],
        k: usize,
    ) -> Result<FoldedTableState> {
        if !data.len().is_multiple_of(hash.input_words()) {
            return Err("partial compact input".into());
        }
        let rows = (data.len() / hash.input_words()) as u64;
        let plan = Plan::compact(hash, k)?;
        self.run(0, Source::Compact(hash, data), rows, seed, plan)
    }

    fn run(
        &self,
        table_idx: u16,
        source: Source<'_>,
        rows: u64,
        seed: &[u8; 32],
        plan: Plan,
    ) -> Result<FoldedTableState> {
        let (width, pack, k) = (
            plan.wires as usize,
            plan.pack as usize,
            plan.columns as usize,
        );
        let public_words = match source {
            Source::Table(t, _) => t.public_ties.div_ceil(32) as usize,
            _ => 0,
        };
        let count = rows.div_ceil((pack * k) as u64);
        if rows.div_ceil(pack as u64) > i32::MAX as u64 / 127 {
            return Err("table exceeds signed fold capacity".into());
        }
        let mut s = Scrub::lock(self)?;
        let mut j = vec![0u32; PROJECTIONS * 2 * plan.words as usize];
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(j.as_mut_ptr().cast::<u8>(), j.len() * 4) };
        draw(seed, b"spliff/bin1", 0).fill(bytes);
        let mut public = vec![0; public_words * pack * k * plan.batch];

        let Work::Replay(privacy) = plan.work else {
            return Err("expected CUDA replay plan".into());
        };
        s.begin(privacy)?;
        s.gpu.start(&plan, &j, seed)?;
        for idx in (0..count as usize).step_by(plan.batch) {
            let batch = plan.batch.min(count as usize - idx);
            let start = (idx * pack * k) as u64;
            let n = (rows - start).min((pack * k * batch) as u64) as u32;
            s.gpu
                .enqueue(&plan, source, start, n, seed, idx, batch, &mut public, None)?;
        }
        #[cfg(test)]
        if matches!(source, Source::Compact(..)) && rows > 0 {
            s.gpu.capture_first_output()?;
        }
        let (folded_z, folded_b4_cm, panel_commitments_digest) = if rows == 0 {
            (
                vec![0; pack * width],
                vec![B4Ring::default(); spliff_core::field::B4_RANK],
                *blake3::Hasher::new_keyed(seed).finalize().as_bytes(),
            )
        } else {
            let batch = s.gpu.finish_panels(&plan, 1, 0.0)?;
            (batch.z, batch.cm, batch.fragments[0])
        };
        let t = s.finish()?;
        let total_witness_bits = rows * width as u64;
        // Same logical witness traffic metric as the CPU engine. Assumes
        // the packed panel is hot for BMMA/fold. It is not a DRAM counter.
        let telemetry = EngineTelemetry {
            device_name: self.name(),
            total_witness_bits,
            estimated_dram_bytes_moved: t.panel_store_bytes + t.commitment_read_bytes,
            trace_ms: t.trace_ms,
            stage1_fused_ms: t.gram_bin1_ms + t.b4_ms + t.fold_ms + t.digest_ms,
            ..Default::default()
        };
        telemetry.assert_no_reread_regression();
        Ok(FoldedTableState {
            table_idx,
            active_rows: rows,
            pack_rows: pack as u16,
            num_panels: count as u32,
            folded_z,
            folded_b4_cm,
            panel_commitments_digest,
            link_eval_claims: vec![],
            telemetry,
        })
    }
}
impl FusedTableEngine for CudaAmpereEngine {
    fn dominance_raw(
        &self,
        raw: &[i64],
        shifts: &[u8],
        winner: usize,
        winner_q20: i32,
    ) -> std::result::Result<Vec<i64>, spliff_prover::ProveError> {
        self.with_linear(|gpu| gpu.dominance(raw, shifts, winner, winner_q20))
            .map_err(|msg| {
                eprintln!("CUDA dominance check failed: {msg}");
                spliff_prover::ProveError::InvalidRow
            })
    }

    fn project_cached_i16(
        &self,
        name: &str,
        first: usize,
        cols: usize,
        r: &[spliff_core::E4],
    ) -> std::result::Result<Vec<spliff_core::E4>, spliff_prover::ProveError> {
        use spliff_prover::ProveError;
        self.with_linear(|gpu| gpu.project_cached(name, first, cols, r))
            .map_err(|_| ProveError::Layout)?
            .ok_or(ProveError::Unsupported)
    }

    fn project_i16(
        &self,
        weights: &[i16],
        r: &[spliff_core::E4],
    ) -> std::result::Result<Vec<spliff_core::E4>, spliff_prover::ProveError> {
        self.with_linear(|gpu| gpu.project(weights, r)).map_err(|msg| {
            eprintln!("CUDA weight projection failed: {msg}");
            spliff_prover::ProveError::Layout
        })
    }

    fn resident_digits(
        &self,
        digits: spliff_prover::stage1::DigitSource<'_>,
        width: usize,
        privacy: PrivacyMode,
    ) -> std::result::Result<
        Box<dyn spliff_prover::stage1::DigitsHandle + '_>,
        spliff_prover::ProveError,
    > {
        session::resident::radix4::upload(self, digits, width, privacy)
    }

    fn radix4_blocks(
        &self,
        key: &[[u64; 128]],
        digits: &[i8],
        privacy: PrivacyMode,
    ) -> std::result::Result<Vec<spliff_prover::stage1::BlockSpectrum>, spliff_prover::ProveError>
    {
        session::resident::radix4::blocks(self, key, digits, privacy)
    }

    fn radix4_tail(
        &self,
        input: &spliff_prover::stage1::Radix4Tail<'_>,
        bind: &mut spliff_prover::stage1::Radix4Bind<'_>,
    ) -> std::result::Result<spliff_core::E4, spliff_prover::ProveError> {
        session::resident::radix4::run(self, input, bind)
    }

    fn accelerated_b4(&self) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "spliff-cuda-ampere"
    }
    fn packed_b4(
        &self,
        fl: &spliff_prover::stage1::FoldedLayout,
        words: &[u64],
        privacy: PrivacyMode,
    ) -> std::result::Result<Vec<u32>, spliff_prover::ProveError> {
        session::resident::packed(self, fl, words, privacy)
    }

    fn resident_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a spliff_prover::stage1::FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> std::result::Result<
        Box<dyn spliff_prover::stage1::ResidentFold + 'a>,
        spliff_prover::ProveError,
    > {
        match session::resident::trace(self, s, fl, streams, statement, privacy, false) {
            // A packed trace must stay on the device. Unsupported normally
            // requests a host retry, which would silently expand the rows.
            Err(spliff_prover::ProveError::Unsupported)
                if streams.iter().any(|s| s.packed_words().is_some()) =>
            {
                eprintln!("packed trace exceeds CUDA resident layout or memory limits");
                Err(spliff_prover::ProveError::Size)
            }
            other => other,
        }
    }

    fn resident_b4_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a spliff_prover::stage1::FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> std::result::Result<
        Box<dyn spliff_prover::stage1::ResidentFold + 'a>,
        spliff_prover::ProveError,
    > {
        session::resident::trace(self, s, fl, streams, statement, privacy, true)
    }

    fn trace_table(
        &self,
        spec: &TableSpec,
        input: &dyn TableInputStream,
        privacy: PrivacyMode,
        sink: &mut spliff_prover::stage1::TraceSink<'_>,
    ) -> std::result::Result<(), spliff_prover::ProveError> {
        use spliff_prover::ProveError;
        let fail = |msg: String| {
            eprintln!("CUDA trace_table failed: {msg}");
            ProveError::Layout
        };
        let (pack, k) = b4::layout(spec.num_wires as usize).ok_or(ProveError::Unsupported)?;
        // The shared fold checks the exact integer cone after placement
        // into global columns. Only W must leave this trace pass.
        let plan = Plan::build(spec, pack, k, Work::Trace).map_err(|_| {
            if spec.check_schedule() {
                ProveError::Unsupported
            } else {
                ProveError::InvalidRow
            }
        })?;
        let rows = usize::try_from(input.total_rows()).map_err(|_| ProveError::Layout)?;
        if rows.div_ceil(pack * k) > u32::MAX as usize {
            return Err(ProveError::Size);
        }
        let mut s = Scrub::lock(self).map_err(fail)?;
        s.begin(privacy).map_err(fail)?;
        s.gpu.start_trace(&plan).map_err(fail)?;
        let height = pack * k;
        let mut public = vec![0; spec.public_ties.div_ceil(32) as usize * height * plan.batch];
        for start in (0..rows).step_by(height * plan.batch) {
            let n = (rows - start).min(height * plan.batch);
            s.gpu
                .enqueue(
                    &plan,
                    Source::Table(spec, input),
                    start as u64,
                    n as u32,
                    &[0; 32],
                    start / height,
                    n.div_ceil(height),
                    &mut public,
                    None,
                )
                .map_err(fail)?;
            let w = s.gpu.packed(&plan, n as u32).map_err(fail)?;
            if let Err(e) = sink(n, pack, w) {
                s.gpu.complete();
                return Err(e);
            }
        }
        s.finish().map_err(fail)?;
        Ok(())
    }
    fn commit_binary_packed(
        &self,
        columns: &[Vec<u64>],
        width: usize,
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> std::result::Result<Vec<u32>, spliff_prover::ProveError> {
        use spliff_prover::ProveError;
        let fail = |msg: String| {
            eprintln!("CUDA commit_binary_packed failed: {msg}");
            ProveError::Layout
        };
        let mut s = Scrub::lock(self).map_err(fail)?;
        let mut tile_index = 0usize;
        let images =
            spliff_cpu::global::commit_packed_with_privacy(columns, width, chunks, privacy, |t| {
                let idx = tile_index;
                tile_index += 1;
                s.mark_dirty(privacy);
                s.gpu.binary_tile(idx, t, privacy).map_err(fail)
            })?;
        s.finish().map_err(fail)?;
        Ok(images)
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
            .expect("CUDA Stage 1")
    }
}

impl spliff_cpu::composite::PanelWorker for CudaAmpereEngine {
    fn shared_engine(&self) -> Option<&dyn FusedTableEngine> {
        Some(self)
    }
    fn label(&self) -> &'static str {
        self.name()
    }
    fn run(
        &self,
        s: &spliff_cpu::panel::Session,
        input: &dyn TableInputStream,
        lane: &mut spliff_cpu::composite::Lane<'_>,
    ) -> Result<()> {
        let plan = Plan::new(s.spec, s.pack, s.capacity, s.privacy)?;
        let mut guard = Scrub::lock(self)?;
        let height = s.capacity * s.pack;
        let mut public = vec![0; s.spec.public_ties.div_ceil(32) as usize * height * plan.batch];
        guard.begin(s.privacy)?;
        guard.gpu.start(&plan, &s.j, &s.seed)?;
        // Keep the two pinned queues fed. A range can span several
        // witness-ring refills before its single sync and compact readback.
        lane.process(128, |r| {
            let trace = guard.gpu.times.trace_ms;
            guard.gpu.reset_range(&plan, r.len())?;
            for idx in r.clone().step_by(plan.batch) {
                let batch = plan.batch.min(r.end - idx);
                let start = (idx * height) as u64;
                let rows = (s.rows - start).min((height * batch) as u64) as u32;
                guard.gpu.enqueue(
                    &plan,
                    Source::Table(s.spec, input),
                    start,
                    rows,
                    &s.seed,
                    idx,
                    batch,
                    &mut public,
                    Some(idx - r.start),
                )?;
                s.record_batch(rows as usize);
            }
            guard.gpu.finish_panels(&plan, r.len(), trace)
        })?;
        guard.finish()?;
        Ok(())
    }
}
