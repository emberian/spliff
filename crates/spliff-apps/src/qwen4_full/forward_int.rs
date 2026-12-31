//! Authenticated reference execution. Keep immutable weights separate from
//! per-sequence state and from the optional accelerator's projection cache.
use super::{
    graph::{self, Graph},
    *,
};
use crate::unsloth_gguf::{co_inference_root, Model};
use rayon::prelude::*;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

pub struct CpuBackend;
impl FullBackend for CpuBackend {
    fn matvec(&mut self, _: &str, _: usize, w: &[i16], x: &[i32], raw: &mut [i64]) -> Result<()> {
        if x.is_empty() || x.len() > 8192 || x.len().checked_mul(raw.len()) != Some(w.len()) {
            return Err("bad matvec dimensions".into());
        }
        // 8192 * 2^15 * 2^31 = 2^59 including both signed minima.
        raw.par_iter_mut()
            .zip(w.par_chunks_exact(x.len()))
            .for_each(|(y, row)| {
                *y = row
                    .iter()
                    .zip(x)
                    .map(|(&a, &b)| i64::from(a) * i64::from(b))
                    .sum();
            });
        Ok(())
    }
}

type CacheKey = (String, usize, usize);
#[derive(Clone)]
struct Cached {
    shifts: Arc<Vec<u8>>,
    weights: Option<Arc<Vec<i16>>>,
}

pub struct FullQwen4IntModel {
    catalog: FullQwen4Catalog,
    paths: [PathBuf; 2],
    dense: bool,
    cache: Mutex<BTreeMap<CacheKey, Cached>>,
    accessed: Mutex<Option<BTreeSet<(String, usize)>>>,
}

impl FullQwen4IntModel {
    /// Public setup checks both full SHA-256 pins. Execution checks the
    /// embedded catalog root and authenticates every page before decoding.
    pub fn open(path: &Path) -> Result<Self> {
        let paths = Model::paths(co_inference_root(path)?);
        let catalog = FullQwen4Catalog::pinned()?;
        for (i, path) in paths.iter().enumerate() {
            let len = File::open(path)?.metadata()?.len();
            for t in catalog.tensors().filter(|t| t.shard == i) {
                let (off, n) = t.page_range(t.page_count() - 1)?;
                if off + n as u64 > len {
                    return Err("truncated Qwen4 shard".into());
                }
            }
        }
        Ok(Self {
            catalog,
            paths,
            dense: true,
            cache: Mutex::default(),
            accessed: Mutex::default(),
        })
    }
    pub fn catalog(&self) -> &FullQwen4Catalog {
        &self.catalog
    }
    pub fn root(&self) -> [u8; 32] {
        self.catalog.root()
    }
    pub fn with_dense_cache(mut self, enabled: bool) -> Self {
        self.dense = enabled;
        self
    }
    pub fn record_pages(&self) {
        *self.accessed.lock().unwrap() = Some(BTreeSet::new());
    }
    pub fn accessed_pages(&self) -> Vec<(String, usize)> {
        self.accessed
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .cloned()
            .collect()
    }
    fn record(&self, name: &str, first: usize, rows: usize) -> Result<()> {
        if let Some(log) = self.accessed.lock().unwrap().as_mut() {
            for p in self.catalog.pages(name, first, rows)? {
                log.insert((name.into(), p));
            }
        }
        Ok(())
    }
    // Only pass raw bytes to catalog methods that authenticate before decoding.
    pub(super) fn load(&self, name: &str, page: usize) -> Result<Vec<u8>> {
        let t = self.catalog.tensor(name)?;
        let (offset, n) = t.page_range(page)?;
        let mut f = File::open(&self.paths[t.shard])?;
        f.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; n];
        f.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    pub(super) fn cached_shifts(
        &self,
        name: &str,
        first: usize,
        rows: usize,
    ) -> Option<Arc<Vec<u8>>> {
        let cache = self.cache.lock().unwrap();
        Some(cache.get(&(name.to_owned(), first, rows))?.shifts.clone())
    }

    pub fn page(&self, name: &str, page: usize) -> Result<Vec<u8>> {
        let bytes = self.load(name, page)?;
        self.catalog.verify_page(name, page, &bytes)?;
        Ok(bytes)
    }
    pub fn read(&self, name: &str, first: usize, rows: usize) -> Result<Vec<i32>> {
        self.record(name, first, rows)?;
        self.catalog
            .read_from(name, first, rows, |s, p| self.load(s, p))
    }
    pub fn matrix(&self, name: &str, first: usize, rows: usize) -> Result<(Vec<i16>, Vec<u8>)> {
        self.record(name, first, rows)?;
        self.catalog
            .matrix_from(name, first, rows, |s, p| self.load(s, p))
    }
    pub fn forward(&self, tokens: &[u32]) -> Result<FullTrace> {
        self.forward_with(tokens, &mut CpuBackend)
    }
    pub fn forward_with(&self, tokens: &[u32], backend: &mut dyn FullBackend) -> Result<FullTrace> {
        self.generate_with(tokens, 1, backend)
    }
    /// The first prediction is attached to the final prompt row. No dummy
    /// token is inserted. Each subsequent row consumes the preceding winner.
    pub fn generate_with(
        &self,
        prompt: &[u32],
        steps: usize,
        backend: &mut dyn FullBackend,
    ) -> Result<FullTrace> {
        validate(prompt, steps)?;
        let mut state = DecodeState::default();
        let mut tokens = Vec::new();
        for &id in prompt {
            tokens.push(self.decode(&mut state, id, backend)?);
        }
        for _ in 1..steps {
            let id = tokens.last().unwrap().head.next_token_id;
            tokens.push(self.decode(&mut state, id, backend)?);
        }
        Ok(FullTrace {
            model_root: self.root(),
            tokens,
        })
    }
    /// Streaming interface for long prompts. A failed step invalidates the
    /// sequence because earlier layers may already have advanced.
    pub fn decode(
        &self,
        state: &mut DecodeState,
        id: u32,
        backend: &mut dyn FullBackend,
    ) -> Result<TokenTrace> {
        if state.failed {
            return Err("discard failed decode state".into());
        }
        let g = Int {
            model: self,
            backend: RefCell::new(backend),
            linear: RefCell::default(),
        };
        let result = graph::step(&g, &mut state.inner, id);
        state.failed = result.is_err();
        result
    }
}

#[derive(Default)]
pub struct DecodeState {
    inner: graph::State<i32>,
    failed: bool,
}

fn validate(prompt: &[u32], steps: usize) -> Result<()> {
    if prompt.is_empty()
        || prompt.iter().any(|&i| i as usize >= VOCAB)
        || steps == 0
        || prompt
            .len()
            .checked_add(steps - 1)
            .is_none_or(|n| n > CONTEXT)
    {
        return Err("bad prompt or generation length".into());
    }
    Ok(())
}

struct Int<'a> {
    model: &'a FullQwen4IntModel,
    backend: RefCell<&'a mut dyn FullBackend>,
    linear: RefCell<Vec<LinearTrace>>,
}

fn top<T: PartialOrd>(x: &[T], k: usize) -> Vec<usize> {
    let mut index: Vec<_> = (0..x.len()).collect();
    let cmp = |&a: &usize, &b: &usize| x[b].partial_cmp(&x[a]).unwrap().then(a.cmp(&b));
    if k < index.len() {
        index.select_nth_unstable_by(k, cmp);
        index.truncate(k);
    }
    index.sort_unstable_by(cmp);
    index
}

impl Graph<i32> for Int<'_> {
    fn stage(&self, name: &'static str) {
        self.backend.borrow_mut().stage(name);
    }
    fn causal(&self, rows: Causal<'_, i32>) -> Result<Option<Vec<i32>>> {
        self.backend.borrow_mut().causal(rows)
    }
    fn argmax(&self, logits: &[i32]) -> Result<u32> {
        self.backend.borrow_mut().argmax(logits)
    }
    fn config(&self) -> &PleConfig {
        self.model.catalog.ple()
    }
    fn constant(&self, q20: i32) -> i32 {
        q20
    }
    fn add(&self, a: i32, b: i32) -> i32 {
        a.saturating_add(b)
    }
    fn sub(&self, a: i32, b: i32) -> i32 {
        a.saturating_sub(b)
    }
    fn mul(&self, a: i32, b: i32) -> i32 {
        fixed::mul(a, b)
    }
    fn div_int(&self, a: i32, n: i32) -> i32 {
        fixed::round_div(a.into(), n.into())
    }
    fn dot(&self, a: &[i32], b: &[i32]) -> i32 {
        fixed::dot(a, b)
    }
    fn lut(&self, kind: fixed::Lut, x: i32) -> i32 {
        fixed::lut(kind, x)
    }
    fn signed_sqrt(&self, x: i32) -> i32 {
        fixed::signed_sqrt(x)
    }
    fn relu(&self, x: i32) -> i32 {
        x.max(0)
    }
    fn norm(&self, x: &[i32], l2: bool) -> Vec<i32> {
        fixed::norm(x, l2)
    }
    fn softmax(&self, x: &[i32]) -> Vec<i32> {
        fixed::softmax(x)
    }
    fn top(&self, x: &[i32], k: usize) -> Vec<usize> {
        top(x, k)
    }
    fn rope(&self, p: usize) -> [(i32, i32); 32] {
        fixed::rope(p)
    }
    fn read(&self, name: &str, first: usize, rows: usize) -> Result<Vec<i32>> {
        self.model.read(name, first, rows)
    }
    fn take_linear(&self) -> Vec<LinearTrace> {
        self.linear.take()
    }
    fn linear(&self, name: &str, first_row: usize, rows: usize, input: &[i32]) -> Result<Vec<i32>> {
        let m = self.model;
        let t = m.catalog.tensor(name)?;
        if t.dims[0] != input.len() {
            return Err(format!("wrong width for {name}").into());
        }
        m.record(name, first_row, rows)?;
        let mut backend = self.backend.borrow_mut();
        let mut raw = vec![0; rows];
        let mut shifts = Vec::with_capacity(rows);
        for (i, out) in raw.chunks_mut(8192).enumerate() {
            let first = first_row + i * 8192;
            let key = (name.to_owned(), first, out.len());
            let cached = m.cache.lock().unwrap().get(&key).cloned();
            if let Some(entry) = cached {
                if backend.cached_matvec(name, first, input, out)? {
                    shifts.extend_from_slice(&entry.shifts);
                    continue;
                }
                if let Some(weights) = entry.weights {
                    backend.matvec(name, first, &weights, input, out)?;
                    shifts.extend_from_slice(&entry.shifts);
                    continue;
                }
            }
            let (w, s) = m.matrix(name, first, out.len())?;
            backend.matvec(name, first, &w, input, out)?;
            shifts.extend_from_slice(&s);
            let weights = (m.dense && t.dims.len() != 3).then(|| Arc::new(w));
            m.cache.lock().unwrap().insert(
                key,
                Cached {
                    weights,
                    shifts: Arc::new(s),
                },
            );
        }
        let output: Vec<_> = raw
            .iter()
            .zip(&shifts)
            .map(|(&y, &s)| fixed::rescale(y, s))
            .collect();
        self.linear.borrow_mut().push(LinearTrace {
            name: name.into(),
            first_row,
            input: input.to_vec(),
            raw,
            shifts,
            output: output.clone(),
        });
        Ok(output)
    }
}

/// Audit path: native GGUF coefficients, f64 accumulation, analytic functions,
/// and a separate causal state. No i16 requantization or integer LUTs.
struct Float<'a>(&'a FullQwen4IntModel);

#[derive(Default)]
pub struct FloatState(graph::State<f64>);

impl FullQwen4IntModel {
    pub fn decode_float(&self, state: &mut FloatState, id: u32) -> Result<TokenTrace<f64>> {
        graph::step(&Float(self), &mut state.0, id)
    }

    pub fn forward_float(&self, prompt: &[u32]) -> Result<Vec<TokenTrace<f64>>> {
        validate(prompt, 1)?;
        let mut s = FloatState::default();
        prompt
            .iter()
            .map(|&t| self.decode_float(&mut s, t))
            .collect()
    }
}

impl Float<'_> {
    fn raw(&self, name: &str, first: usize, rows: usize) -> Result<Vec<u8>> {
        self.0
            .catalog
            .bytes_from(name, first, rows, |s, p| self.0.load(s, p))
    }
}

impl Graph<f64> for Float<'_> {
    fn config(&self) -> &PleConfig {
        self.0.catalog.ple()
    }
    fn constant(&self, q20: i32) -> f64 {
        match q20 {
            92682 => 128f64.sqrt().recip(),
            23170 => 2048f64.sqrt().recip(),
            _ => f64::from(q20) / f64::from(SCALE),
        }
    }
    fn add(&self, a: f64, b: f64) -> f64 {
        a + b
    }
    fn sub(&self, a: f64, b: f64) -> f64 {
        a - b
    }
    fn mul(&self, a: f64, b: f64) -> f64 {
        a * b
    }
    fn div_int(&self, a: f64, n: i32) -> f64 {
        a / f64::from(n)
    }
    fn dot(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
    fn lut(&self, kind: fixed::Lut, x: f64) -> f64 {
        use fixed::Lut::*;
        match kind {
            Sigmoid => 1. / (1. + (-x).exp()),
            Silu => x / (1. + (-x).exp()),
            Exp => x.exp(),
            Softplus => x.max(0.) + (-x.abs()).exp().ln_1p(),
        }
    }
    fn signed_sqrt(&self, x: f64) -> f64 {
        if x == 0. {
            0.
        } else {
            x.signum() * x.abs().max(1e-6).sqrt()
        }
    }
    fn relu(&self, x: f64) -> f64 {
        x.max(0.)
    }
    fn norm(&self, x: &[f64], l2: bool) -> Vec<f64> {
        let d = if l2 { 1. } else { x.len() as f64 };
        let inv = (self.dot(x, x) / d + 1e-6).sqrt().recip();
        x.iter().map(|v| v * inv).collect()
    }
    fn softmax(&self, x: &[f64]) -> Vec<f64> {
        let m = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut p: Vec<_> = x.iter().map(|&z| (z - m).exp()).collect();
        let sum: f64 = p.iter().sum();
        for v in &mut p {
            *v /= sum;
        }
        p
    }
    fn top(&self, x: &[f64], k: usize) -> Vec<usize> {
        top(x, k)
    }
    fn rope(&self, p: usize) -> [(f64, f64); 32] {
        std::array::from_fn(|j| {
            let (s, c) = (p as f64 * 10_000_000f64.powf(-(j as f64) / 32.)).sin_cos();
            (c, s)
        })
    }
    fn read(&self, name: &str, first: usize, rows: usize) -> Result<Vec<f64>> {
        let t = self.0.catalog.tensor(name)?;
        let raw = self.raw(name, first, rows)?;
        let mut out = vec![0.; t.dims[0] * rows];
        for (b, row) in raw
            .chunks_exact(t.row_bytes())
            .zip(out.chunks_exact_mut(t.dims[0]))
        {
            weights::float_row(t, b, row)?;
        }
        Ok(out)
    }
    fn linear(&self, name: &str, first: usize, rows: usize, x: &[f64]) -> Result<Vec<f64>> {
        let t = self.0.catalog.tensor(name)?;
        if t.dims[0] != x.len() {
            return Err("bad floating matvec".into());
        }
        let mut out = vec![0.; rows];
        for (i, chunk) in out.chunks_mut(8192).enumerate() {
            let raw = self.raw(name, first + i * 8192, chunk.len())?;
            chunk
                .par_iter_mut()
                .zip(raw.par_chunks_exact(t.row_bytes()))
                .try_for_each_init(
                    || vec![0.; x.len()],
                    |row, (z, b)| -> Result<()> {
                        weights::float_row(t, b, row)?;
                        *z = self.dot(x, row);
                        Ok(())
                    },
                )?;
        }
        Ok(out)
    }
}

impl FullQwen4IntModel {
    /// Feed the accepted next token and the target's pre-mixer residual to
    /// the separate draft block. This is a proposal for the following token.
    pub fn draft(&self, trace: &FullTrace, next: u32) -> Result<DraftTrace> {
        if trace.model_root != self.root() || trace.tokens.len() > CONTEXT {
            return Err("invalid draft target".into());
        }
        let mut cpu = CpuBackend;
        let g = Int {
            model: self,
            backend: RefCell::new(&mut cpu),
            linear: RefCell::default(),
        };
        graph::draft(&g, trace, next)
    }
}

impl LmHeadTrace {
    /// Temperature one, top-k, deterministic inverse CDF. Supply a uniform
    /// 64-bit draw for sampling. k=1 is the lowest-index greedy winner.
    pub fn sample_top_k(&self, k: usize, draw: u64) -> Result<u32> {
        if k == 0 || k > self.logits.len() {
            return Err("invalid sample size".into());
        }
        let ids = top(&self.logits, k);
        let peak = self.logits[ids[0]];
        let weights: Vec<_> = ids
            .iter()
            .map(|&i| fixed::lut(fixed::Lut::Exp, self.logits[i].saturating_sub(peak)) as u64)
            .collect();
        let total = weights.iter().sum::<u64>();
        let mut target = ((draw as u128 * total as u128) >> 64) as u64;
        for (id, w) in ids.into_iter().zip(weights) {
            if target < w {
                return Ok(id as u32);
            }
            target -= w;
        }
        unreachable!("draw is strictly below total")
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

impl FullQwen4IntModel {
    /// Layer-major prefill for callers that only need the last winner.
    /// Keep one layer's history and discard each row's trace immediately.
    /// Disable the dense cache to bound host memory for single-shot runs.
    pub fn predict(&self, prompt: &[u32]) -> Result<u32> {
        validate(prompt, 1)?;
        let mut cpu = CpuBackend;
        let g = Int {
            model: self,
            backend: RefCell::new(&mut cpu),
            linear: RefCell::default(),
        };
        let mut rows = Vec::with_capacity(prompt.len());
        for &id in prompt {
            rows.push(g.read("token_embd.weight", id as usize, 1)?.repeat(STREAMS));
        }
        for l in 0..LAYERS {
            let mut state = graph::LayerState::default();
            for (i, row) in rows.iter_mut().enumerate() {
                let input = std::mem::take(row);
                *row = graph::layer(&g, &mut state, &prompt[..=i], l, input)?.output;
            }
        }
        Ok(graph::head(&g, rows.last().unwrap())?.next_token_id)
    }
}
