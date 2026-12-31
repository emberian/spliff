//! Exact Qwen4 contractions over shared, row-major i16 panels.
use super::{
    runtime::{output, Buffer, Device, Kernel, Pool},
    MetalAmxEngine,
};
use spliff_core::{PrivacyMode, E4};
use spliff_prover::ProveError;
use std::{collections::HashMap, sync::Arc};

type Proof<T> = Result<T, ProveError>;
const DIM: usize = 8192;
const PANEL: usize = 8192;
const SPLIT: usize = 256;
const VOCAB: usize = 248_320;

type Key = (String, usize, usize, usize);
struct Matrix(Buffer);
// SAFETY: only owned, fully initialized MTLBuffers enter the cache. Every
// command binding a Matrix is read-only and holds its Arc until completion.
unsafe impl Send for Matrix {}
unsafe impl Sync for Matrix {}

#[derive(Default)]
pub(super) struct Cache {
    panels: HashMap<Key, Arc<Matrix>>,
    bytes: usize,
}

impl MetalAmxEngine {
    fn matrix(&self, key: &Key) -> Proof<Option<Arc<Matrix>>> {
        let cache = self.matrices.lock().map_err(|_| ProveError::Layout)?;
        Ok(cache.panels.get(key).cloned())
    }

    /// Execute one forward panel from a pinned catalog. Supplied weights
    /// refresh the key. With no weights a miss leaves raw untouched.
    pub fn matvec_i16(
        &self,
        name: &str,
        first: usize,
        weights: Option<&[i16]>,
        input: &[i32],
        raw: &mut [i64],
    ) -> Proof<bool> {
        let (cols, rows) = (input.len(), raw.len());
        if !(1..=DIM).contains(&cols)
            || !(1..=PANEL).contains(&rows)
            || weights.is_some_and(|w| w.len() != rows * cols)
        {
            return Err(ProveError::Layout);
        }
        let _pool = Pool::new();
        let d = self.device.job(PrivacyMode::ZkConstantTime);
        let key = (name.to_owned(), first, cols, rows);
        let matrix = if let Some(w) = weights {
            // The decoder may drop or reuse w as soon as matvec returns.
            // SAFETY: copy the initialized i16s once into owned shared storage.
            let buf = unsafe { d.copy_input(w) }.ok_or(ProveError::Unsupported)?;
            Arc::new(Matrix(buf))
        } else if let Some(hit) = self.matrix(&key)? {
            hit
        } else {
            return Ok(false);
        };
        let width = d.upload(&[cols as u32]);
        // SAFETY: each group reads a checked row and writes one i64.
        // The command completes before either borrowed slice is released.
        unsafe {
            let x = d.input(input).ok_or(ProveError::Unsupported)?;
            output(&d, raw, rows, "qwen_matvec", |dst, pool| {
                let mut cmd = d.commands(pool);
                cmd.dispatch(
                    Kernel::qwen_matvec,
                    &[&matrix.0, &x, dst, &width],
                    [rows, 1, 1],
                );
                Ok(cmd.commit().wait())
            })?;
        }
        if weights.is_some() {
            let mut cache = self.matrices.lock().map_err(|_| ProveError::Layout)?;
            if let Some(old) = cache.panels.remove(&key) {
                cache.bytes -= old.0.len() * 4;
            }
            // Bound retained weights by the device working set. Additional
            // panels can still run and fall back to authenticated pages.
            let bytes = matrix.0.len() * 4;
            if cache.bytes + bytes <= self.device.working_set() {
                cache.panels.insert(key, matrix);
                cache.bytes += bytes;
            }
        }
        Ok(true)
    }
}

#[cfg(feature = "spliff-apps")]
impl spliff_apps::qwen4_full::FullBackend for &MetalAmxEngine {
    fn matvec(
        &mut self,
        name: &str,
        first: usize,
        weights: &[i16],
        input: &[i32],
        raw: &mut [i64],
    ) -> spliff_apps::Result<()> {
        self.matvec_i16(name, first, Some(weights), input, raw)
            .map_err(|e| format!("Metal matvec failed: {e:?}"))?;
        Ok(())
    }

    fn cached_matvec(
        &mut self,
        name: &str,
        first: usize,
        input: &[i32],
        raw: &mut [i64],
    ) -> spliff_apps::Result<bool> {
        Ok(self
            .matvec_i16(name, first, None, input, raw)
            .map_err(|e| format!("Metal cached matvec failed: {e:?}"))?)
    }
}

enum Weights<'a> {
    Rows(&'a [i16]),
    Cached(&'a Buffer),
}

pub(super) fn project(device: &Device, w: &[i16], r: &[E4]) -> Proof<Vec<E4>> {
    if r.is_empty() || !w.len().is_multiple_of(r.len()) {
        return Err(ProveError::Layout);
    }
    let cols = w.len() / r.len();
    if !(1..=DIM).contains(&cols) {
        return Err(ProveError::Layout);
    }
    project_rows(device, Weights::Rows(w), cols, r)
}

pub(super) fn project_cached(
    engine: &MetalAmxEngine,
    name: &str,
    first: usize,
    cols: usize,
    r: &[E4],
) -> Proof<Vec<E4>> {
    let panel = engine
        .matrix(&(name.to_owned(), first, cols, r.len()))?
        .ok_or(ProveError::Unsupported)?;
    project_rows(&engine.device, Weights::Cached(&panel.0), cols, r)
}

fn project_rows(device: &Device, weights: Weights<'_>, cols: usize, r: &[E4]) -> Proof<Vec<E4>> {
    let _pool = Pool::new();
    let d = device.job(PrivacyMode::ZkConstantTime);
    let parts = d
        .try_buffer(cols * 8 * r.len().min(PANEL).div_ceil(SPLIT))
        .ok_or(ProveError::Unsupported)?;
    let mut result = vec![E4::ZERO; cols];
    // SAFETY: E4 is four u64s. Each split writes cols E4s and the merge
    // writes exactly cols results. Borrowed panels and challenges outlive
    // the commands reading them, including on the final partial tile.
    unsafe {
        output(&d, &mut result, cols, "qwen_project", |dst, _| {
            let mut ms = 0.0;
            for (i, chunk) in r.chunks(PANEL).enumerate() {
                let pool = Pool::new();
                let rows = chunk.len();
                let upload;
                let w = match weights {
                    Weights::Rows(w) => {
                        let start = i * PANEL * cols;
                        upload = d
                            .input(&w[start..start + rows * cols])
                            .ok_or(ProveError::Unsupported)?;
                        &upload
                    }
                    Weights::Cached(panel) => panel,
                };
                let coins = d.input(chunk).ok_or(ProveError::Unsupported)?;
                let shape = d.upload(&[cols as u32, rows as u32, SPLIT as u32, u32::from(i != 0)]);
                let mut cmd = d.commands(&pool);
                cmd.dispatch(
                    Kernel::qwen_project,
                    &[w, &coins, &parts, &shape],
                    [cols.div_ceil(8), rows.div_ceil(SPLIT), 1],
                );
                cmd.dispatch(
                    Kernel::qwen_merge,
                    &[&parts, dst, &shape],
                    [(4 * cols).div_ceil(128), 1, 1],
                );
                ms += cmd.commit().wait();
            }
            Ok(ms)
        })?;
    }
    Ok(result)
}

pub(super) fn dominance(
    device: &Device,
    raw: &[i64],
    shifts: &[u8],
    winner: usize,
    score: i32,
) -> Proof<Vec<i64>> {
    let n = raw.len();
    if !(2..=VOCAB).contains(&n) || shifts.len() != n || winner >= n {
        return Err(ProveError::InvalidRow);
    }
    let _pool = Pool::new();
    let d = device.job(PrivacyMode::ZkConstantTime);
    let shape = d.upload(&[n as u32, winner as u32, score as u32, 0]);
    let invalid = d.upload(&[0]);
    // Round the output to a whole page so the vocabulary can be mapped.
    let mut margins = vec![0i64; (n - 1).next_multiple_of(2048)];
    // SAFETY: one output per non-winner, in order. The last rounded-up
    // group checks n before reading either input or writing the margin.
    unsafe {
        let scores = d.input(raw).ok_or(ProveError::Unsupported)?;
        let scales = d.input(shifts).ok_or(ProveError::Unsupported)?;
        output(&d, &mut margins, n - 1, "qwen_margins", |dst, pool| {
            let mut cmd = d.commands(pool);
            cmd.dispatch(
                Kernel::qwen_margins,
                &[&scores, &scales, dst, &invalid, &shape],
                [(n - 1).div_ceil(128), 1, 1],
            );
            Ok(cmd.commit().wait())
        })?;
        if invalid.read(1)[0] != 0 {
            return Err(ProveError::InvalidRow);
        }
    }
    margins.truncate(n - 1);
    Ok(margins)
}

#[cfg(test)]
mod tests;
