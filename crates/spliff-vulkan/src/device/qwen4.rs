//! A projected opening can request a matrix while the trace still holds
//! its queue. Give the model a separate context, created only on first use.
use super::*;
use crate::VulkanRdnaEngine;
use spliff_apps::qwen4_full::{fixed, Causal, Mixing};
use spliff_core::E4;
use spliff_prover::ProveError;
use std::collections::HashMap;

const DIM: usize = 8192;
const VOCAB: usize = 248320;
type Key = (String, usize, usize, usize);

pub(crate) struct Linear {
    gpu: Gpu,
    // Only public integer matrix panels survive calls. Never retain
    // sequence state or challenges in this map.
    weights: HashMap<Key, Buffer>,
    remaining: usize,
}

impl Drop for Linear {
    fn drop(&mut self) {
        // SAFETY: every dispatch ends in a blocking finish. The device
        // still belongs to this context until after this destructor.
        unsafe {
            let _ = self.gpu.device.device_wait_idle();
            for (_, b) in self.weights.drain() {
                self.gpu.device.destroy_buffer(b.handle, None);
                self.gpu.device.free_memory(b.memory, None);
            }
        }
    }
}

impl VulkanRdnaEngine {
    fn with_linear<T>(&self, f: impl FnOnce(&mut Linear) -> Result<T>) -> Result<T> {
        let mut state = self
            .linear
            .lock()
            .map_err(|_| "Vulkan model queue poisoned")?;
        if state.is_none() {
            let mut gpu = Gpu::open(self.index)?;
            if !gpu.int64 {
                return Err("Qwen4 needs Vulkan shaderInt64".into());
            }
            gpu.privacy = PrivacyMode::ZkConstantTime;
            // Leave the majority of the device-local heap for proofs.
            let heap = gpu.memory.memory_heaps[..gpu.memory.memory_heap_count as usize]
                .iter()
                .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|h| h.size)
                .max()
                .unwrap_or(0);
            let remaining = (heap / 8).min(1 << 30) as usize;
            *state = Some(Linear {
                gpu,
                weights: HashMap::new(),
                remaining,
            });
        }
        f(state.as_mut().unwrap())
    }

    pub(crate) fn projection(
        &self,
        cols: usize,
        r: &[E4],
        weights: Option<&[i16]>,
        panel: Option<(&str, usize)>,
    ) -> std::result::Result<Vec<E4>, ProveError> {
        if !(1..=DIM).contains(&cols)
            || r.is_empty()
            || weights.is_some_and(|w| r.len().checked_mul(cols) != Some(w.len()))
        {
            return Err(ProveError::Layout);
        }
        self.with_linear(|s| {
            let mut out = vec![E4::ZERO; cols];
            for (part, c) in r.chunks(DIM).enumerate() {
                let rows = c.len();
                let src = if let Some((name, first)) = panel {
                    let Some(b) = s.weights.get(&(
                        name.to_owned(),
                        first
                            .checked_add(part * DIM)
                            .ok_or("matrix offset overflow")?,
                        cols,
                        rows,
                    )) else {
                        return Ok(None);
                    };
                    s.bind(b, cols * rows);
                    0
                } else {
                    let start = part * DIM * cols;
                    s.upload(&weights.ok_or("missing Qwen4 weights")?[start..start + rows * cols])?
                };
                let gpu = &mut s.gpu;
                let aux = gpu.upload_e4(src, c);
                let dst = aux + cols as u32 * 8 * rows.div_ceil(256) as u32;
                let end = dst + 8 * cols as u32;
                gpu.begin(0..aux, 0..0)?;
                gpu.stamp(1);
                let groups = (cols as u32).div_ceil(32);
                let args = [cols as u32, rows as u32, src, dst, aux];
                for op in 1..=2 {
                    let [x, y, a, b, d] = args;
                    gpu.dispatch(
                        QWEN4,
                        &[op, x, y, a, b, d],
                        groups,
                        if op == 1 { y.div_ceil(256) } else { 1 },
                    );
                    gpu.barrier();
                }
                gpu.finish(dst..end)?;
                for (v, pair) in out.iter_mut().zip(gpu.read(dst..end).chunks_exact(8)) {
                    *v = v.add(E4(std::array::from_fn(|j| {
                        super::super::resident::decode(&pair[2 * j..])
                    })));
                }
            }
            Ok(Some(out))
        })
        .map_err(|e| {
            eprintln!("Vulkan Qwen4 projection: {e}");
            ProveError::Layout
        })?
        .ok_or(ProveError::Unsupported)
    }

    pub(crate) fn margins(
        &self,
        raw: &[i64],
        shifts: &[u8],
        winner: usize,
        score: i32,
    ) -> std::result::Result<Vec<i64>, ProveError> {
        if !(2..=VOCAB).contains(&raw.len())
            || winner >= raw.len()
            || shifts.len() != raw.len()
            || shifts.iter().any(|&s| s > 24)
        {
            return Err(ProveError::InvalidRow);
        }
        let values = self
            .with_linear(|s| {
                let gpu = &mut s.gpu;
                let n = raw.len() as u32;
                let dst = n * 3;
                let input = gpu.inputs(0..dst);
                for (w, &x) in input.chunks_exact_mut(2).zip(raw) {
                    w[0] = x as u32;
                    w[1] = (x >> 32) as u32;
                }
                for (w, &shift) in input[(2 * n) as usize..].iter_mut().zip(shifts) {
                    *w = shift.into();
                }
                gpu.begin(0..dst, 0..0)?;
                gpu.stamp(1);
                gpu.dispatch(
                    QWEN4,
                    &[3, winner as u32, n, 0, dst, score as u32],
                    (n - 1).div_ceil(128),
                    1,
                );
                let region = dst..dst + 2 * (n - 1);
                gpu.finish(region.clone())?;
                Ok(gpu
                    .read(region)
                    .chunks_exact(2)
                    .map(|v| crate::resident::decode(v) as i64)
                    .collect::<Vec<_>>())
            })
            .map_err(|_| ProveError::Layout)?;
        if values.iter().any(|&v| v < 0) {
            return Err(ProveError::InvalidRow);
        }
        Ok(values)
    }
}

impl Linear {
    fn bind(&self, b: &Buffer, len: usize) {
        let info = [vk::DescriptorBufferInfo::default()
            .buffer(b.handle)
            .range(len.div_ceil(2) as u64 * 4)];
        // SAFETY: the previous submission completed and the cache owns
        // this panel for the duration of the next submission.
        unsafe {
            self.gpu.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(self.gpu.set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info)],
                &[],
            );
        }
    }
    fn upload(&self, w: &[i16]) -> Result<u32> {
        self.gpu.bind_aux(None);
        let end = self.gpu.upload_digits(0, &w[..w.len() & !1])?;
        if w.len() % 2 == 1 {
            self.gpu.upload(end, &[w[w.len() - 1] as u16 as u32]);
            Ok(end + 1)
        } else {
            Ok(end)
        }
    }
}

impl Linear {
    fn matvec(&mut self, key: Key, w: Option<&[i16]>, x: &[i32], out: &mut [i64]) -> Result<bool> {
        let (cols, rows) = (x.len(), out.len());
        if !(1..=DIM).contains(&cols)
            || !(1..=DIM).contains(&rows)
            || w.is_some_and(|v| v.len() != cols * rows)
        {
            return Err("invalid Qwen4 matvec dimensions".into());
        }
        let src = if let Some(w) = w {
            self.upload(w)?
        } else if let Some(b) = self.weights.get(&key) {
            self.bind(b, rows * cols);
            0
        } else {
            return Ok(false);
        };
        let gpu = &mut self.gpu;
        let dst = src + cols as u32;
        for (word, &value) in gpu.inputs(src..dst).iter_mut().zip(x) {
            *word = value as u32
        }
        gpu.begin(0..dst, 0..0)?;
        gpu.stamp(1);
        gpu.dispatch(
            QWEN4,
            &[0, cols as u32, rows as u32, src, dst, 0],
            (rows as u32).div_ceil(4),
            1,
        );
        let bytes = src as usize * 4;
        if w.is_some() {
            // Invalidate first. If retention fails the ordinary uncached
            // operation is still valid and a later lookup will miss.
            let old = self.weights.remove(&key);
            if old.is_some() {
                self.remaining += bytes;
            }
            let mut b = old.unwrap_or_default();
            if bytes <= self.remaining && self.weights.len() < 512 {
                // SAFETY: b is private to this device. The copy reads
                // only the weight prefix, disjoint from input and output.
                unsafe {
                    if b.handle != vk::Buffer::null()
                        || b.create(
                            &gpu.device,
                            &gpu.memory,
                            vk::MemoryPropertyFlags::DEVICE_LOCAL,
                            bytes as u64,
                        )
                        .is_ok()
                    {
                        gpu.device.cmd_copy_buffer(
                            gpu.cmd,
                            gpu.vram.handle,
                            b.handle,
                            &[copy(0..src)],
                        );
                        self.weights.insert(key.clone(), b);
                        self.remaining -= bytes;
                    } else {
                        gpu.device.destroy_buffer(b.handle, None);
                        gpu.device.free_memory(b.memory, None);
                    }
                }
            }
        }
        let region = dst..dst + 2 * rows as u32;
        if let Err(e) = gpu.finish(region.clone()) {
            // A failed upload must never become a cache hit.
            if let Some(b) = self.weights.remove(&key) {
                unsafe {
                    gpu.device.destroy_buffer(b.handle, None);
                    gpu.device.free_memory(b.memory, None);
                }
            }
            return Err(e);
        }
        for (dst, v) in out.iter_mut().zip(gpu.read(region).chunks_exact(2)) {
            *dst = crate::resident::decode(v) as i64
        }
        Ok(true)
    }
}

impl spliff_apps::qwen4_full::FullBackend for &VulkanRdnaEngine {
    fn matvec(
        &mut self,
        name: &str,
        first: usize,
        w: &[i16],
        x: &[i32],
        out: &mut [i64],
    ) -> spliff_apps::Result<()> {
        self.with_linear(|s| {
            s.matvec(
                (name.to_owned(), first, x.len(), out.len()),
                Some(w),
                x,
                out,
            )
        })?;
        Ok(())
    }
    fn cached_matvec(
        &mut self,
        name: &str,
        first: usize,
        x: &[i32],
        out: &mut [i64],
    ) -> spliff_apps::Result<bool> {
        Ok(self.with_linear(|s| {
            s.matvec((name.to_owned(), first, x.len(), out.len()), None, x, out)
        })?)
    }
    fn argmax(&mut self, scores: &[i32]) -> spliff_apps::Result<u32> {
        if !(1..=VOCAB).contains(&scores.len()) {
            return Err("invalid logit count".into());
        }
        Ok(self.with_linear(|s| {
            let gpu = &mut s.gpu;
            let n = scores.len() as u32;
            for (w, &v) in gpu.inputs(0..n).iter_mut().zip(scores) {
                *w = v as u32
            }
            gpu.begin(0..n, 0..0)?;
            gpu.stamp(1);
            gpu.dispatch(QWEN4, &[4, 0, n, 0, n, 0], 1, 1);
            gpu.finish(n..n + 1)?;
            Ok(gpu.read(n..n + 1)[0])
        })?)
    }
    fn causal(&mut self, rows: Causal<'_, i32>) -> spliff_apps::Result<Option<Vec<i32>>> {
        let (delta, n, nx, kw, vw, heads) = match rows.mixing {
            Mixing::Delta(f) if f.len() == rows.keys.len() => (1u32, f.len(), 2048, 2048, 4096, 32),
            Mixing::Attention(ids) if !ids.is_empty() => (0, ids.len(), 4096, 512, 512, 16),
            _ => return Err("invalid causal mixing".into()),
        };
        if rows.query.len() != nx || rows.keys.len() != rows.values.len() {
            return Err("invalid query or history".into());
        }
        if n == 0 {
            return Ok(Some(vec![0; 4096]));
        }
        let stride = kw + vw + if delta != 0 { 32 } else { 0 };
        if n > (ARENA_WORDS as usize - nx - 1025 - 4096) / (stride + heads) {
            return Ok(None);
        }
        let lut = (nx + n * stride) as u32;
        let aux = lut + if delta == 0 { 1025 } else { 0 };
        let dst = aux + (heads * n) as u32;
        let heads = heads as u32;
        Ok(Some(self.with_linear(|s| {
            let g = &mut s.gpu;
            let data = g.inputs(0..aux);
            for (w, &x) in data[..nx].iter_mut().zip(rows.query) {
                *w = x as u32
            }
            for (i, row) in data[nx..lut as usize].chunks_exact_mut(stride).enumerate() {
                let (j, extra) = match rows.mixing {
                    Mixing::Attention(ids) => (ids[i], &[][..]),
                    Mixing::Delta(f) => (i, f[i].as_slice()),
                };
                if j >= rows.keys.len()
                    || rows.keys[j].len() != kw
                    || rows.values[j].len() != vw
                    || kw + vw + extra.len() != stride
                {
                    return Err("invalid causal key/value row".into());
                }
                for (w, &x) in row
                    .iter_mut()
                    .zip(rows.keys[j].iter().chain(&rows.values[j]).chain(extra))
                {
                    *w = x as u32
                }
            }
            for (i, w) in data[lut as usize..].iter_mut().enumerate() {
                *w = fixed::sample(fixed::Lut::Exp, i) as u32;
            }
            g.begin(0..aux, 0..0)?;
            g.stamp(1);
            let n = n as u32;
            g.dispatch(QWEN4, &[5, delta, n, lut, dst, aux], n.div_ceil(4), heads);
            g.barrier();
            if delta == 0 {
                g.dispatch(QWEN4, &[6, delta, n, lut, dst, aux], 1, heads);
                g.barrier();
            }
            g.dispatch(QWEN4, &[7, delta, n, lut, dst, aux], 32 / heads, heads);
            g.finish(dst..dst + 4096)?;
            Ok(g.read(dst..dst + 4096).iter().map(|&v| v as i32).collect())
        })?))
    }
}

#[cfg(test)]
mod tests;
