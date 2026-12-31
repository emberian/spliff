use crate::{
    device::{self, Gpu, ARENA_WORDS},
    digest::Digest,
    trace::Program,
};
use spliff_core::{b4::shoup, field::B4_RANK, B4Ring, BitSliceOp, TableSpec, B4_N, B4_P1, B4_P2};
use std::ops::Range;

pub const MAX_WIDTH: u32 = spliff_cpu::panel::MAX_WIDTH as u32;
const RING_WORDS: u32 = 16 * 1024 * 1024 / 4;
pub(super) const STRIPE_WORDS: u32 = 16 << 20;
pub(super) const IMAGE: u32 = (B4_RANK * B4_N * 2) as u32;
pub use spliff_core::b4::ROOTS;

// Term counts fit in the arena. Use the top two bits to select a
// bit-sliced implementation from the public coefficients alone.
fn affine_descriptor(terms: &[u32]) -> u32 {
    let n = terms.len() as u32;
    let coefficient = |t: u32| (t >> 24) as i8;
    if matches!(n, 3 | 4)
        && coefficient(terms[terms.len() - 1]) == -2
        && terms[..terms.len() - 1]
            .iter()
            .all(|&t| coefficient(t) == 1)
    {
        return n | (1 << 30);
    }
    let norm: u64 = terms
        .iter()
        .map(|&t| u64::from(coefficient(t).unsigned_abs()))
        .sum();
    if norm <= 254 {
        n | (1 << 31)
    } else {
        n
    }
}

// fold_int8 uses unsigned byte dots and removes 128 per set bit.
pub(super) fn biased_alpha(values: [i8; 4]) -> u32 {
    u32::from_le_bytes(values.map(|x| x as u8)) ^ 0x8080_8080
}

pub(super) fn shoup_pair(a: u32, b: u32) -> [u32; 4] {
    [a, b, shoup(a, B4_P1)[1], shoup(b, B4_P2)[1]]
}

/// Ten words per op: opcode, destination, seven operands, second destination.
/// Public planes precede hint planes. Both the TPU and Vulkan
/// consume this program in order. Hint loads copy from immutable inputs
/// into reusable wires. Constants and public wires cannot be overwritten.
pub fn schedule(t: &TableSpec) -> Result<Vec<u32>, String> {
    use BitSliceOp::*;
    if !(2..=MAX_WIDTH).contains(&t.num_wires)
        || t.public_ties > t.num_wires - 2
        || t.num_hints > MAX_WIDTH
    {
        return Err("invalid Vulkan table shape".into());
    }
    // CSA temporaries occupy private slots above the physical wire range.
    let schedule = t.lower_popcounts().ok_or("invalid PopCount schedule")?;
    let mut planes = t.num_wires as usize;
    if schedule.len() != t.forward_schedule.len() {
        planes += spliff_core::srel::POPCOUNT_SCRATCH;
    }
    let mut assigned = vec![false; planes];
    assigned[..2].fill(true);
    let mut code = Vec::new();
    for j in 0..t.public_ties {
        assigned[2 + j as usize] = true;
        code.extend([0, 2 + j, j, 0, 0, 0, 0, 0, 0, 0]);
    }
    for op in schedule.iter() {
        let args = match *op {
            Hint { dst, hint_idx } if hint_idx < t.num_hints => {
                [0, dst, t.public_ties + hint_idx, 0, 0, 0, 0, 0, 0, 0]
            }
            Hint { .. } => return Err("invalid hint".into()),
            And { dst, a, b } => [1, dst, a, b, 0, 0, 0, 0, 0, 0],
            Xor { dst, a, b } => [2, dst, a, b, 0, 0, 0, 0, 0, 0],
            Not { dst, a } => [3, dst, a, 0, 0, 0, 0, 0, 0, 0],
            Maj3 { dst, a, b, c } => [4, dst, a, b, c, 0, 0, 0, 0, 0],
            PopCount { .. } => unreachable!("lowered above"),
            SkipAdd {
                dst_lo,
                dst_hi,
                inputs: [a, b, c, d, e, f, g],
            } => [5, dst_lo, a, b, c, d, e, f, g, dst_hi],
        };
        if args[0] != 0
            && args[2..9]
                .iter()
                .any(|&w| assigned.get(w as usize) != Some(&true))
        {
            return Err("schedule reads undefined wire".into());
        }
        if args[0] == 5 && args[1] == args[9] {
            return Err("aliased SkipAdd outputs".into());
        }
        for dst in [args[1], args[9]]
            .into_iter()
            .take(1 + usize::from(args[0] == 5))
        {
            if dst as usize >= planes || dst < 2 + t.public_ties {
                return Err("invalid destination".into());
            }
            assigned[dst as usize] = true;
        }
        code.extend(args);
    }
    // Unwritten structural padding is a zero wire.
    for (dst, defined) in assigned[..t.num_wires as usize].iter().enumerate() {
        if !defined {
            code.extend([2, dst as u32, 0, 0, 0, 0, 0, 0, 0, 0]);
        }
    }
    Ok(code)
}

pub enum Binding<'a> {
    #[cfg(test)]
    Fixed(&'a [i8]),
    Transcript(&'a mut Digest, bool),
}
pub struct Plan {
    init: Vec<u32>,
    trace: [u32; 19],
    producer: usize,
    public_words: u32,
    pub batch_size: usize,
    gram: [u32; 15],
    commit: [u32; 19],
    pub(super) stripe: u32,
    fold: [u32; 12],
    output: Range<u32>,
    dynamic: u32,
    ring_step: u32,
    cv_words: u32,
    scratch: u32,
}

impl Plan {
    // Key in natural NTT order, [active_ring, rank, frequency].
    pub fn new(
        program: Program<'_>,
        k: u32,
        pack: u32,
        key: &[B4Ring],
        positive: &[u32],
        negative: &[u32],
    ) -> Result<Self, String> {
        Self::build(program, k, pack, key, positive, negative, None)
    }

    pub fn resident(
        program: Program<'_>,
        k: u32,
        partial: bool,
        chunks: &[spliff_core::OneHotChunkSpec],
    ) -> Result<Self, String> {
        Self::build(program, k, 1, &[], &[], &[], Some((partial, chunks)))
    }

    fn build(
        program: Program<'_>,
        k: u32,
        pack: u32,
        key: &[B4Ring],
        positive: &[u32],
        negative: &[u32],
        resident: Option<(bool, &[spliff_core::OneHotChunkSpec])>,
    ) -> Result<Self, String> {
        let Program {
            spec: t,
            kernel: producer,
            code: mut init,
        } = program;
        let m = t.num_wires.checked_mul(pack).ok_or("panel too large")?;
        if !(2..=MAX_WIDTH).contains(&m)
            || !(1..=64).contains(&pack)
            || k == 0
            || k > 1024
            || !k.is_multiple_of(32)
            || t.num_hints > MAX_WIDTH
        {
            return Err("unsupported Vulkan panel shape".into());
        }
        let words = m.div_ceil(256) * 8;
        let rings = m.div_ceil(256);
        if (!key.is_empty() && key.len() != rings as usize * B4_RANK)
            || positive.len() > words as usize * 1024
            || positive.len() != negative.len()
            || !positive.len().is_multiple_of(words as usize)
        {
            return Err("invalid B4 or Bin1 shape".into());
        }
        if init.len() > ARENA_WORDS as usize || words * k > RING_WORDS {
            return Err("Vulkan arena exhausted".into());
        }
        let steps = init.len() as u32;
        let v = steps;
        // If there are no additional cone rows, Gram is W^T W. Its
        // zero-padded ring stride is safe even for unaligned widths.
        let nv = if resident.is_none() && (key.is_empty() || t.constraints.is_empty()) {
            0
        } else {
            let mut cone = spliff_cpu::cone::Cone::new(t)?;
            if matches!(resident, Some((true, _))) {
                // Active XOR W gives zero on missing rows. All panels
                // of a partial table contribute these complements.
                cone.rows
                    .extend((0..t.num_wires).map(|i| [spliff_cpu::cone::XOR | 1, i]));
            }
            if cone.rows.len() == t.num_wires as usize {
                0
            } else {
                let rows = u32::try_from(cone.rows.len())
                    .ok()
                    .and_then(|rows| rows.checked_mul(pack))
                    .filter(|&n| n <= MAX_WIDTH * 4)
                    .ok_or("oversized projection")?;
                if cone.rows.as_flattened().len() + cone.terms.len()
                    > ARENA_WORDS as usize - init.len()
                {
                    return Err("Vulkan projection metadata too large".into());
                }
                for [first, len] in &mut cone.rows {
                    if *first & spliff_cpu::cone::AFFINE != 0 {
                        let at = (*first & !spliff_cpu::cone::AFFINE) as usize;
                        *len = affine_descriptor(&cone.terms[at..at + *len as usize]);
                    }
                }
                init.extend_from_slice(cone.rows.as_flattened());
                init.extend(cone.terms);
                rows
            }
        };
        let hot = if key.is_empty() {
            Default::default()
        } else {
            spliff_core::b4::OneHotPlan::new(t, pack as usize)
        };
        let mask = init.len() as u32;
        init.extend_from_slice(&hot.mask);
        // Validate whole logical selectors, even when the SIMD plan splits
        // a long chunk or falls back to dense arithmetic for overlaps.
        let chunks = init.len() as u32;
        let mut selectors = Vec::new();
        if let Some(checked) = resident
            .map(|(_, c)| c)
            .or_else(|| (!key.is_empty()).then_some(t.onehot_chunks.as_slice()))
        {
            if checked.len() > (RING_WORDS / k / pack) as usize {
                return Err("too many Vulkan selectors".into());
            }
            for chunk in checked {
                let len = 1u32
                    .checked_shl(chunk.log_width.into())
                    .ok_or("selector width")?;
                if len > t.num_wires || chunk.base_wire > t.num_wires - len {
                    return Err("selector outside row".into());
                }
                for row in 0..pack {
                    selectors.push([row * t.num_wires + chunk.base_wire, len]);
                }
            }
        }
        let nc = selectors.len() as u32;
        init.extend_from_slice(selectors.as_flattened());
        let spans = if hot.mask.is_empty() {
            0
        } else {
            let mut lists = vec![Vec::new(); rings as usize];
            for (i, &[start, len]) in selectors.iter().enumerate() {
                for r in start / 256..=(start + len - 1) / 256 {
                    lists[r as usize].push(i as u32);
                }
            }
            let spans = init.len();
            init.resize(spans + 3 * lists.len(), 0);
            for (r, list) in lists.into_iter().enumerate() {
                let at = spans + 3 * r;
                init[at] = init.len() as u32;
                init.extend(list);
                init[at + 1] = init.len() as u32;
                init[at + 2] = u32::from(hot.mask[r * 8..r * 8 + 8].iter().any(|&x| x != u32::MAX));
            }
            spans as u32
        };
        let powers = init.len() as u32;
        init.extend(hot.powers);
        let vw = nv.div_ceil(32);
        init.resize(init.len().next_multiple_of(4), 0);
        let tw = init.len() as u32;
        if !key.is_empty() {
            init.extend(spliff_core::b4::simd_twiddles(ROOTS));
        }
        let a = init.len() as u32;
        init.reserve(key.len() * 1024 + positive.len() * 2);
        // Reorder the natural key once to match the wave NTT registers.
        append_key(&mut init, key);
        let jrows = positive.len() as u32 / words;
        let pos = init.len() as u32;
        // Replay samples independent masks. Equal bits cancel, so
        // canonicalize to the support and its negative subset first.
        init.extend(positive.iter().zip(negative).map(|(p, n)| p ^ n));
        let neg = init.len() as u32;
        init.extend(positive.iter().zip(negative).map(|(p, n)| n & !p));
        for i in 0..jrows {
            let start = (neg + i * words) as usize;
            let bias: u32 = init[start..start + words as usize]
                .iter()
                .map(|x| x.count_ones())
                .sum();
            init.push(bias);
        }
        if init.len() > ARENA_WORDS as usize {
            return Err("Vulkan panel metadata too large".into());
        }
        let dynamic = init.len() as u32;
        let weights = dynamic + k / 4;

        let hint_words = (t.num_hints + t.public_ties)
            .checked_mul(pack * (k / 32))
            .filter(|&w| w < ARENA_WORDS)
            .ok_or("too many hints")?;
        // Render-only and resident plans have no replay weights, images
        // or digest. Keep the packed batch within its 16 MiB allocation.
        let replay = u32::from(!key.is_empty());
        let batch_size =
            (RING_WORDS / (words * k).max(hint_words).max(replay * IMAGE * k / 4)).clamp(1, 64);
        let hints = dynamic + replay * batch_size * (k / 4 + 4 * k);
        let z = (hints + hint_words * batch_size + m).next_multiple_of(2) - m;
        let image = z + m;
        let output = z..image + IMAGE;
        let gram = output.end;
        let bin = gram + k * k;
        let images = bin + jrows * k;
        let planes = if key.is_empty() {
            hints + hint_words * batch_size
        } else {
            images + IMAGE * k * batch_size
        };
        let packed = planes + m * (k / 32) * batch_size;
        let packed_v = packed + words * k * batch_size;
        let selectors = packed_v + vw * k;
        let invalid = selectors + nc * k;
        let scratch = invalid + 1;
        let cv_words = replay * (128 + (4 + k * (IMAGE + k + jrows)).div_ceil(256 * 64)) * 8;
        let ntt = (scratch + cv_words * batch_size).next_multiple_of(2);
        // Wide tables can exceed the arena if all evaluations coexist.
        // Reuse the same suffix for consecutive, disjoint ring stripes.
        let stripe = (ARENA_WORDS.saturating_sub(ntt).min(STRIPE_WORDS) / (k * 512)).min(rings);
        if ntt > ARENA_WORDS || (!key.is_empty() && stripe == 0) {
            return Err("Vulkan arena exhausted".into());
        }
        Ok(Self {
            init,
            producer,
            public_words: if producer != device::TRACE_WINDOW {
                t.public_ties / 32
            } else {
                0
            },
            trace: [
                0,
                m,
                k,
                pack,
                0,
                0,
                steps,
                hints,
                planes,
                packed,
                v,
                nv,
                packed_v,
                t.num_wires,
                hint_words,
                invalid,
                chunks,
                nc,
                selectors,
            ],
            batch_size: batch_size as usize,
            gram: [
                packed,
                packed_v,
                pos,
                neg,
                gram,
                bin,
                k,
                jrows,
                words,
                vw,
                mask,
                chunks,
                if spans == 0 { 0 } else { nc },
                selectors,
                0,
            ],
            commit: [
                packed, words, ntt, tw, a, images, mask, spans, powers, selectors, k, 0, rings, 0,
                0, 0, 0, 0, 0,
            ],
            stripe,
            fold: [planes, k, dynamic, 0, z, m, images, image, weights, 0, 0, 0],
            output,
            dynamic,
            ring_step: words * k,
            cv_words,
            scratch,
        })
    }

    pub(super) fn commit_columns(gpu: &Gpu, mut p: [u32; 19], cols: u32, stripe: u32) {
        let rings = p[12];
        p[13] = cols;
        p[18] = gpu.zero_skip();
        for first in (0..rings).step_by(stripe as usize) {
            p[11] = first;
            p[12] = (rings - first).min(stripe);
            if first != 0 {
                gpu.barrier();
            }
            gpu.dispatch(device::B4_NTT_PANEL, &p, cols.next_multiple_of(16), p[12]);
            gpu.barrier();
            gpu.dispatch(
                device::B4_GEMM_16COL,
                &p,
                cols.div_ceil(4),
                (B4_RANK.div_ceil(2) * 256 / 64) as u32,
            );
        }
    }

    pub fn inputs<'g>(&self, gpu: &'g mut Gpu, count: usize) -> &'g mut [u32] {
        assert!((1..=self.batch_size).contains(&count));
        let start = self.trace[7];
        gpu.inputs(start..start + self.trace[14] * count as u32)
    }

    pub fn prepare(
        &self,
        gpu: &mut Gpu,
        batch: crate::trace::Inputs<'_>,
        parallel: bool,
    ) -> Result<(), spliff_prover::ProveError> {
        let height = (self.trace[2] * self.trace[3]) as usize;
        let dst = self.inputs(gpu, batch.rows.div_ceil(height));
        batch.fill(dst, height, self.public_words != 0, parallel)
    }

    fn begin_trace(&mut self, gpu: &Gpu, batch_rows: u32, first: bool) -> Result<u32, String> {
        let k = self.trace[2];
        let count = batch_rows.div_ceil(k * self.trace[3]);
        if count == 0 || count as usize > self.batch_size {
            return Err("incorrect panel data length".into());
        }
        let hints = self.trace[7]..self.trace[7] + self.trace[14] * count;
        let clear = if first { self.output.clone() } else { 0..0 };
        if !self.init.is_empty() {
            gpu.upload(0, &self.init);
            gpu.begin(0..self.init.len() as u32, clear)?;
            if !hints.is_empty() {
                gpu.copy_upload(hints);
            }
            self.init = Vec::new();
        } else {
            gpu.begin(hints, clear)?;
        }
        // A short final group writes only the live CV slots.
        gpu.clear(self.trace[15]..self.scratch + self.cv_words * count);
        gpu.barrier();
        self.trace[4] = batch_rows;
        self.trace[5] = gpu.zero_skip();
        let groups = if self.producer == device::TRACE_WINDOW {
            k / 32 * self.trace[3]
        } else {
            // Transpose input words into the temporary plane area.
            let mut inputs = self.trace;
            inputs[0] = 5;
            // Compiled writers consume public u32 words
            // directly alongside the transposed private hints.
            inputs[17] = self.public_words;
            gpu.dispatch(device::TRACE_BITSLICE, &inputs, inputs[14] / 128, count);
            gpu.barrier();
            if self.producer == device::TRACE_KECCAK {
                k
            } else {
                k / 32
            }
        };
        gpu.dispatch(self.producer, &self.trace, groups, count);
        gpu.barrier();
        gpu.stamp(1);
        Ok(count)
    }

    fn pack(&self, gpu: &Gpu, slot: u32, packed: u32, cone: bool) {
        let mut params = self.trace;
        let k = params[2];
        params[8] += slot * params[1] * (k / 32);
        params[9] = packed;
        let compiled = self.producer != device::TRACE_WINDOW;
        if compiled && !cone {
            return;
        }
        params[0] = if compiled { 4 } else { 1 };
        gpu.dispatch(
            device::TRACE_BITSLICE,
            &params,
            params[1].div_ceil(256) * 2,
            k / 32,
        );
        if compiled {
            gpu.barrier(); // W -> planes before projection and folding
        }
        if cone && params[11] != 0 {
            params[0] = 2;
            gpu.dispatch(
                device::TRACE_BITSLICE,
                &params,
                params[11].div_ceil(128),
                k / 32,
            );
        }
        if cone && params[17] != 0 {
            gpu.barrier();
            params[0] = 3;
            params[4] = self.trace[4] - slot * k * self.trace[3];
            gpu.dispatch(
                device::TRACE_BITSLICE,
                &params,
                (params[17] * k).div_ceil(128),
                1,
            );
        }
        gpu.barrier();
    }

    pub fn keep(
        &mut self,
        gpu: &mut Gpu,
        storage: &device::Storage<'_>,
        offset: u32,
        rows: u32,
    ) -> Result<bool, String> {
        let count = self.begin_trace(gpu, rows, false)?;
        let k = self.trace[2];
        let base = self.trace[9];
        for slot in 0..count {
            let packed = base + slot * self.ring_step;
            let mut gram = self.gram;
            // A table can have selectors even when its cone is just W.
            self.pack(gpu, slot, packed, gram[9] != 0 || self.trace[17] != 0);
            if gram[9] == 0 {
                gram[1] = packed;
                gram[9] = gram[8];
            }
            gram[14] = 1;
            gpu.dispatch(device::GRAM_BIN1, &gram, k / 16, k / 16);
            gpu.barrier();
        }
        gpu.store(storage, offset, base..base + count * self.ring_step);
        let invalid = self.trace[15];
        gpu.finish(invalid..invalid + 1)?;
        Ok(gpu.read(invalid..invalid + 1)[0] == 0)
    }

    pub fn trace_only<'g>(&mut self, gpu: &'g mut Gpu, rows: u32) -> Result<&'g [u32], String> {
        let count = self.begin_trace(gpu, rows, false)?;
        let base = self.trace[9];
        for i in 0..count {
            self.pack(gpu, i, base + i * self.ring_step, false);
        }
        let range = base..base + count * self.ring_step;
        gpu.finish(range.clone())?;
        Ok(gpu.read(range))
    }

    /// One product submission and one fold submission for the whole batch.
    /// Reuse W/V/Gram after each digest, retain only planes, C and compact CVs.
    pub fn run<'g>(
        &mut self,
        gpu: &'g mut Gpu,
        panels: &[(u32, i32)],
        first: bool,
        mut binding: Binding<'_>,
    ) -> Result<([f64; 3], &'g [u32]), String> {
        let k = self.trace[2];
        let height = k * self.trace[3];
        if self.commit[4] == self.gram[2] {
            return Err("missing B4 key".into());
        }
        if panels.is_empty()
            || panels.len() > self.batch_size
            || panels
                .iter()
                .enumerate()
                .any(|(i, &(n, _))| n == 0 || n > height || (i + 1 < panels.len() && n != height))
        {
            return Err("invalid panel batch".into());
        }
        let batch_rows = panels.iter().map(|x| x.0).sum();
        let count = self.begin_trace(gpu, batch_rows, first)?;
        let mut leaves = Vec::with_capacity(panels.len());
        for (slot, &(rows, _)) in panels.iter().enumerate() {
            let slot = slot as u32;
            let cols = rows.div_ceil(self.trace[3]);
            let packed = self.trace[9] + slot * self.ring_step;
            self.pack(gpu, slot, packed, true);
            let mut gram = self.gram;
            gram[0] = packed;
            if gram[9] == 0 {
                gram[1] = packed;
                gram[9] = gram[8];
            }
            let mut commit = self.commit;
            commit[0] = packed;
            commit[5] += IMAGE * k * slot;
            gpu.dispatch(device::GRAM_BIN1, &gram, k / 16, (k + gram[7]).div_ceil(16));
            Self::commit_columns(gpu, commit, cols, self.stripe);
            gpu.barrier();
            match &mut binding {
                Binding::Transcript(digest, _) => leaves.push(digest.record(
                    gpu,
                    &gram,
                    commit[5],
                    self.scratch + self.cv_words * slot,
                    rows,
                    cols,
                )),
                #[cfg(test)]
                Binding::Fixed(_) => leaves.push(0),
            }
            gpu.barrier();
        }
        let range = self.trace[15]..self.scratch + self.cv_words * count;
        let mut times = gpu.finish(range.clone())?;
        let data = gpu.read(range);
        if data[0] != 0 {
            return Err("non-Boolean cone or invalid one-hot selector".into());
        }
        let mut weights = Vec::with_capacity(panels.len() * (k / 4 + 4 * k) as usize);
        let mut range = 0..0;
        for (slot, &(rows, beta)) in panels.iter().enumerate() {
            let cols = rows.div_ceil(self.trace[3]);
            let mut padded = [0i8; 1024];
            let alpha = &mut padded[..k as usize];
            match &mut binding {
                Binding::Transcript(digest, last) => {
                    if *last {
                        range = self.output.clone();
                    }
                    digest.consume(
                        &data[1 + slot * self.cv_words as usize..],
                        leaves[slot],
                        &mut alpha[..cols as usize],
                    )
                }
                #[cfg(test)]
                Binding::Fixed(a) => {
                    assert_eq!(panels.len(), 1);
                    assert_eq!(a.len(), cols as usize);
                    range = self.output.start..self.commit[5] + IMAGE * cols;
                    alpha[..cols as usize].copy_from_slice(a);
                }
            };
            for c in alpha.chunks_exact(4) {
                weights.push(biased_alpha([c[0], c[1], c[2], c[3]]));
            }
            for &x in alpha.iter() {
                let w = i64::from(x) * i64::from(beta);
                weights.extend(shoup_pair(
                    w.rem_euclid(B4_P1.into()) as u32,
                    w.rem_euclid(B4_P2.into()) as u32,
                ));
            }
        }
        gpu.upload(self.dynamic, &weights);
        gpu.begin(self.dynamic..self.dynamic + weights.len() as u32, 0..0)?;
        gpu.stamp(1);
        for (slot, &(rows, beta)) in panels.iter().enumerate() {
            let slot = slot as u32;
            let mut fold = self.fold;
            fold[0] += slot * self.trace[1] * (k / 32);
            fold[2] += slot * (k / 4 + 4 * k);
            fold[3] = beta as u32;
            fold[6] += slot * k * IMAGE;
            fold[8] += slot * (k / 4 + 4 * k);
            fold[9] = rows.div_ceil(self.trace[3]);
            fold[11] = gpu.zero_skip();
            gpu.dispatch(
                device::FOLD_INT8,
                &fold,
                IMAGE.max(self.trace[1]).div_ceil(128),
                1,
            );
            gpu.barrier();
        }
        let end = gpu.finish(range.clone())?;
        times[1] += end[1];
        times[2] += end[2];
        Ok((times, gpu.read(range)))
    }
}

pub(super) fn append_key(init: &mut Vec<u32>, key: &[B4Ring]) {
    for ring in key {
        for slot in 0..B4_N {
            let f =
                ((slot >> 5) & 3) + (slot & 128) + 4 * ((slot as u8).reverse_bits() as usize >> 3);
            init.extend(shoup_pair(ring.p1[f], ring.p2[f]));
        }
    }
}

pub fn unpack(data: &[u32], m: usize) -> (Vec<i32>, Vec<B4Ring>) {
    let z = data[..m].iter().map(|&v| v as i32).collect();
    let cm = data[m..m + IMAGE as usize]
        .chunks_exact(B4_N * 2)
        .map(|r| B4Ring {
            p1: std::array::from_fn(|j| r[j * 2]),
            p2: std::array::from_fn(|j| r[j * 2 + 1]),
        })
        .collect();
    (z, cm)
}

/// Commit an already transposed global tile. No trace, Bin1 draw or
/// replay fold is performed here.
pub fn binary_tile(gpu: &mut Gpu, t: &spliff_cpu::global::Tile<'_>) -> Result<Vec<u32>, String> {
    let cols = (t.w.len() / t.stride) as u32;
    let k = cols.next_multiple_of(32);
    let plan = Plan::new(Program::packed(&t.spec), k, 1, t.key, &[], &[])?;
    let mut params = plan.trace;
    let packed = params[9];
    let invalid = params[15];
    gpu.upload(0, &plan.init);
    gpu.upload(packed, &t.w);
    // Copy disjoint ranges. A contiguous copy would needlessly upload
    // the unused batch and trace storage.
    gpu.begin(0..plan.init.len() as u32, invalid..invalid + 1)?;
    gpu.copy_upload(packed..packed + t.w.len() as u32);
    if cols < k {
        gpu.clear(packed + cols * t.stride as u32..packed + k * t.stride as u32);
    }
    gpu.barrier();
    if params[17] != 0 {
        params[0] = 3;
        gpu.dispatch(
            device::TRACE_BITSLICE,
            &params,
            (params[17] * k).div_ceil(128),
            1,
        );
        gpu.barrier();
    }
    gpu.stamp(1);
    Plan::commit_columns(gpu, plan.commit, cols, plan.stripe);
    let data = plan.commit[5]..plan.commit[5] + cols * IMAGE;
    gpu.copy_download(invalid..invalid + 1);
    gpu.finish(data.clone())?;
    if gpu.read(invalid..invalid + 1)[0] != 0 {
        return Err("multi-hot selector".into());
    }
    let mut out = Vec::with_capacity(data.len());
    for r in gpu.read(data).chunks_exact(512) {
        out.extend(r.iter().step_by(2));
        out.extend(r.iter().skip(1).step_by(2));
    }
    Ok(out)
}
