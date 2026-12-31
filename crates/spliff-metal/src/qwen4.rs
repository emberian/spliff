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
    fn argmax(&mut self, logits: &[i32]) -> spliff_apps::Result<u32> {
        if !(1..=VOCAB).contains(&logits.len()) {
            return Err("invalid logit count".into());
        }
        let pool = Pool::new();
        let d = self.device.job(PrivacyMode::ZkConstantTime);
        let groups = logits.len().div_ceil(1024);
        let partial = d.buffer(2 * groups);
        let best = d.buffer(2);
        let first = d.upload(&[logits.len() as u32, 0]);
        let second = d.upload(&[groups as u32, 1]);
        // SAFETY: one u64 per group, including the final reduction. The
        // borrowed logits stay live until both kernels have completed.
        unsafe {
            let input = d.input(logits).ok_or("Metal logit allocation failed")?;
            let mut cmd = d.commands(&pool);
            cmd.dispatch(
                Kernel::qwen_argmax,
                &[&input, &partial, &first],
                [groups, 1, 1],
            );
            cmd.dispatch(Kernel::qwen_argmax, &[&partial, &best, &second], [1, 1, 1]);
            cmd.commit().wait();
            Ok(!best.read(2)[0])
        }
    }

    fn causal(
        &mut self,
        rows: spliff_apps::qwen4_full::Causal<'_, i32>,
    ) -> spliff_apps::Result<Option<Vec<i32>>> {
        use spliff_apps::qwen4_full::{fixed, Mixing, CONTEXT};
        let (n, delta, kw, vw, stride) = match rows.mixing {
            Mixing::Delta(decays) if decays.len() == rows.keys.len() => {
                (decays.len(), true, 2048, 4096, 6176)
            }
            Mixing::Attention(ids) if !ids.is_empty() => (ids.len(), false, 512, 512, 1024),
            _ => return Err("invalid causal row selection".into()),
        };
        if rows.keys.len() != rows.values.len()
            || rows.query.len() != if delta { 2048 } else { 4096 }
            || n > CONTEXT
        {
            return Err("invalid causal dimensions".into());
        }
        if n == 0 {
            return Ok(Some(vec![0; 4096]));
        }
        // The indexer selects at most 512 four-token blocks and three
        // pending rows. GQA needs all selected scores for normalization.
        if !delta && n > PANEL {
            return Ok(None);
        }
        // Keep the DeltaNet staging buffer below 13 MiB at any history
        // length. Carry both halves of the dot until the last tile.
        let tile = if delta { n.min(512) } else { n };
        let _pool = Pool::new();
        let d = self.device.job(PrivacyMode::ZkConstantTime);
        let mut history = d
            .try_buffer(tile * stride)
            .ok_or("Metal history allocation failed")?;
        let coeff = d.buffer(tile * if delta { 32 } else { 16 });
        let carry = d.buffer(4096 * 4);
        let lut = (!delta).then(|| {
            let table: [u32; 1025] =
                std::array::from_fn(|i| fixed::sample(fixed::Lut::Exp, i) as u32);
            d.upload(&table)
        });
        // SAFETY: i32 and u32 have identical layout. The typed query,
        // history and four-word shape are valid through the synchronous
        // dispatch. Each output coordinate has one writer.
        unsafe {
            let query = d.input(rows.query).ok_or("Metal query allocation failed")?;
            let dst = d.buffer(4096);
            for first in (0..n).step_by(tile) {
                let count = tile.min(n - first);
                for t in 0..count {
                    let i = first + t;
                    let (j, extra) = match rows.mixing {
                        Mixing::Delta(f) => (i, f[i].as_slice()),
                        Mixing::Attention(ids) => (ids[i], &[][..]),
                    };
                    if j >= rows.keys.len()
                        || rows.keys[j].len() != kw
                        || rows.values[j].len() != vw
                        || kw + vw + extra.len() != stride
                    {
                        return Err("invalid causal history row".into());
                    }
                    let mut offset = t * stride;
                    for field in [rows.keys[j].as_slice(), rows.values[j].as_slice(), extra] {
                        history.write_at(
                            offset,
                            std::slice::from_raw_parts(field.as_ptr().cast(), field.len()),
                        );
                        offset += field.len();
                    }
                }
                let pool = Pool::new();
                let shape = d.upload(&[
                    count as u32,
                    u32::from(delta),
                    u32::from(first != 0),
                    u32::from(first + count == n),
                ]);
                let mut cmd = d.commands(&pool);
                cmd.dispatch(
                    Kernel::qwen_scores,
                    &[&query, &history, &coeff, &shape],
                    [count, 16, 1],
                );
                if let Some(table) = &lut {
                    cmd.dispatch(Kernel::qwen_softmax, &[&coeff, table, &shape], [16, 1, 1]);
                }
                cmd.dispatch(
                    Kernel::qwen_context,
                    &[&history, &coeff, &carry, &dst, &shape],
                    [32, 1, 1],
                );
                cmd.commit().wait();
            }
            Ok(Some(dst.read_signed(4096).to_vec()))
        }
    }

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
