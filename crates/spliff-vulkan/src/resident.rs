//! The proof owns packed W and the global Gram triangle across both
//! transcript barriers. Only images, selected link words, Y, G and Z leave.
use crate::{
    device::{self, Gpu, Lease, Storage, ARENA_WORDS},
    panel::{self, Plan, IMAGE},
    trace::{Inputs, Program},
    VulkanRdnaEngine,
};
use rayon::prelude::*;
use spliff_core::{b4, PrivacyMode, Ring60, SrelBundle};
use spliff_prover::{
    stage1::{
        FoldRow, FoldedLayout, ResidentFold, TensorBin1, W0Contraction, W0Source, BIN1_R, MAX_LOG_J,
        S1_BLOCK, S1_RANK,
    },
    ProveError::{self, *},
    TableInputStream,
};

pub type Proof<T> = Result<T, ProveError>;

mod wide;

enum Writer<'a> {
    Scheduled(Box<Plan>),
    Packed(&'a [u64]),
}

// pm60.comp indexes 512 rings per key row and reduces two chunks.
const _: () = assert!(S1_BLOCK == 512);

pub fn failure(msg: String) -> ProveError {
    eprintln!("Vulkan execution failed: {msg}");
    Layout
}

struct Table {
    offset: u32,
    pitch: u32,
    width: u32,
}

struct State<'a> {
    gpu: Lease<'a>,
    engine: &'a VulkanRdnaEngine,
    b4: bool,
    cache: crate::w0::Cache<'a>,
    trace: Option<Storage<'a>>,
    split: Vec<Option<crate::quotient::Key<'a>>>,
    fl: &'a FoldedLayout,
    tables: Vec<Table>,
}

impl Drop for State<'_> {
    fn drop(&mut self) {
        let mut storages = self.cache.take_storages();
        for key in self.split.drain(..).flatten() {
            storages.push(key.buffer);
        }
        if let Some(trace) = self.trace.take() {
            storages.push(trace);
        }
        self.gpu.bind_aux(None);
        if let Err(msg) = self.gpu.release_all(storages) {
            eprintln!("Vulkan standalone fold could not clear device memory: {msg}");
        }
    }
}

fn check_k(k: usize) -> Proof<()> {
    if !(32..=1024).contains(&k) || !k.is_power_of_two() {
        return Err(Unsupported);
    }
    Ok(())
}

pub fn trace<'a>(
    engine: &'a VulkanRdnaEngine,
    s: &'a SrelBundle,
    fl: &'a FoldedLayout,
    streams: &[&dyn TableInputStream],
    statement: &[u8],
    privacy: PrivacyMode,
    b4: bool,
) -> Proof<Box<dyn ResidentFold + 'a>> {
    let k = fl.k;
    check_k(k)?;
    let nt = s.tables.len();
    if nt == 0
        || streams.len() != nt
        || [
            fl.n.len(),
            fl.p_cnt.len(),
            fl.w_rings.len(),
            fl.has_partial.len(),
            fl.c_pack.len(),
            fl.sb_cnt.len(),
            fl.v_cnt.len(),
        ]
        .iter()
        .any(|&n| n != nt)
    {
        return Err(Layout);
    }
    if fl.log_j > MAX_LOG_J
        || !(6..=fl.log_j).contains(&fl.w_bits_max)
        || fl.p_bits > fl.log_j
        || fl.t_bits > fl.log_j
        || fl.log_j != fl.t_bits + fl.p_bits + fl.w_bits_max
        || nt as u64 > 1u64 << fl.t_bits
    {
        return Err(Unsupported);
    }
    // Include selectors registered implicitly by Shout, Twist and Hotwire.
    // A shifted window needs an additional upper bound beyond exact-one.
    let selectors = if s.tables.iter().any(|t| !t.onehot_chunks.is_empty())
        || !s.shout_roms.is_empty()
        || !s.twist_memories.is_empty()
        || s.hotwire.as_ref().is_some_and(|h| !h.regions.is_empty())
    {
        let layout = spliff_verify::links::fold::Layout::with_arity(s, fl.n.clone(), statement, k)
            .ok_or(Unsupported)?;
        if !layout.windows.is_empty() {
            return Err(Unsupported);
        }
        Some(layout.chunks)
    } else {
        None
    };
    let mut plans = Vec::new();
    let mut tables = Vec::new();
    let gram_words = k * (k + 1);
    let mut len = gram_words;
    for (t, spec) in s.tables.iter().enumerate() {
        // A packed identity-hint trace has no gate program or full-panel
        // scratch. Only this path may exceed the general writer's limit.
        let hints = if b4 {
            None
        } else {
            wide::hints(spec, streams[t], fl.n[t])
        };
        if !(2..=panel::MAX_WIDTH).contains(&spec.num_wires) && hints.is_none() {
            return Err(Unsupported);
        }
        if !spec.check_schedule() {
            return Err(InvalidRow);
        }
        let width = spec.num_wires;
        let wr = width.div_ceil(64) as usize;
        let n = fl.n[t];
        let np = fl.p_cnt[t];
        if n == 0
            || n > u32::MAX as usize
            || streams[t].total_rows() != n as u64
            || wr != fl.w_rings[t]
            || np != n.div_ceil(k)
            || fl.has_partial[t] != (n % k != 0)
            || np as u64 > 1u64 << fl.p_bits
            || (64 * wr) as u64 > 1u64 << fl.w_bits_max
            || fl.sb_cnt[t] != wr.div_ceil(S1_BLOCK)
            || fl.c_pack[t] == 0
            || (!b4 && fl.c_pack[t] > (S1_BLOCK / wr).max(1))
        {
            return Err(Layout);
        }
        let pitch = width.div_ceil(256) * 8;
        tables.push(Table {
            offset: len as u32,
            pitch,
            width,
        });
        len = np
            .checked_mul(k * pitch as usize)
            .and_then(|words| len.checked_add(words))
            .filter(|&n| n <= u32::MAX as usize / 4)
            .ok_or(Unsupported)?;
        plans.push(if let Some(rows) = hints {
            Writer::Packed(rows)
        } else {
            let program = Program::new(spec).map_err(|_| Unsupported)?;
            let chunks = selectors.as_ref().map_or(&[][..], |all| &all[t]);
            let plan = Plan::resident(program, k as u32, fl.has_partial[t], chunks)
                .map_err(|_| Unsupported)?;
            Writer::Scheduled(Box::new(plan))
        });
    }
    if b4 {
        for t in 0..nt {
            shape(fl, t)?;
        }
    }
    let gpu = Lease::new(&engine.gpu, privacy).map_err(failure)?;
    if !gpu.int64 && !b4 {
        return Err(Unsupported);
    }
    let storage = gpu.alloc(len).map_err(|_| Unsupported)?;
    let mut state = State {
        gpu,
        trace: Some(storage),
        split: (0..nt).map(|_| None).collect(),
        fl,
        tables,
        engine,
        b4,
        cache: Default::default(),
    };
    let storage = state.trace.as_ref().unwrap();
    state.gpu.bind_aux(Some(storage));
    state.gpu.begin(0..0, 0..gram_words as u32).map_err(failure)?;
    state.gpu.stamp(1);
    state.gpu.store(storage, 0, 0..gram_words as u32);
    state.gpu.finish(0..0).map_err(failure)?;
    let mut public_base = 0usize;
    for (t, writer) in plans.iter_mut().enumerate() {
        let plan = match writer {
            Writer::Scheduled(plan) => plan,
            Writer::Packed(rows) => {
                let chunks = selectors.as_ref().map_or(&[][..], |all| &all[t]);
                wide::trace(&mut state.gpu, &state.tables[t], k, fl.n[t], rows, chunks)?;
                // Packed hint tables have no public ties.
                continue;
            }
        };
        let spec = &s.tables[t];
        let ties = spec.public_ties as usize;
        let end = fl.n[t]
            .checked_mul(ties)
            .and_then(|bits| public_base.checked_add(bits))
            .filter(|&x| x.div_ceil(8) <= statement.len())
            .ok_or(InvalidRow)?;
        for first in (0..fl.p_cnt[t]).step_by(plan.batch_size) {
            let count = (fl.p_cnt[t] - first).min(plan.batch_size);
            let rows = (fl.n[t] - first * k).min(count * k);
            plan.prepare(
                &mut state.gpu,
                Inputs {
                    spec,
                    stream: streams[t],
                    start: (first * k) as u64,
                    rows,
                    statement: Some((statement, public_base)),
                },
                true,
            )?;
            let offset = state.tables[t].offset + (first * k) as u32 * state.tables[t].pitch;
            if !plan.keep(&mut state.gpu, storage, offset, rows as u32).map_err(failure)? {
                return Err(InvalidRow);
            }
        }
        public_base = end;
    }
    Ok(Box::new(state))
}

fn shape(fl: &FoldedLayout, t: usize) -> Proof<(u32, u32, u32)> {
    check_k(fl.k)?;
    let (wr, pack, np) = fl.b4_geometry(t).ok_or(Layout)?;
    Ok((
        wr as u32,
        pack as u32,
        u32::try_from(np).map_err(|_| Layout)?,
    ))
}

pub fn packed(
    engine: &VulkanRdnaEngine,
    fl: &FoldedLayout,
    words: &[u64],
    privacy: PrivacyMode,
) -> Proof<Vec<u32>> {
    if fl.n.len() != 1 {
        return Err(Layout);
    }
    let (wr, _, np) = shape(fl, 0)?;
    if words.len() != np as usize * fl.k * wr as usize {
        return Err(Layout);
    }
    let mut gpu = Lease::new(&engine.gpu, privacy).map_err(failure)?;
    let storage = gpu.alloc(words.len() * 2).map_err(|_| Unsupported)?;
    let result = (|| {
        gpu.bind_aux(Some(&storage));
        for (i, chunk) in words.chunks(1 << 21).enumerate() {
            let n = gpu.upload_u64(chunk);
            gpu.begin(0..n, 0..0).map_err(failure)?;
            gpu.stamp(1);
            gpu.store(&storage, (i as u32) << 22, 0..n);
            gpu.finish(0..0).map_err(failure)?;
        }
        stacked(&mut gpu, fl, 0, 0, 2 * wr)
    })();
    gpu.bind_aux(None);
    gpu.release(storage).map_err(failure)?;
    result
}

fn stacked(
    gpu: &mut Gpu,
    fl: &FoldedLayout,
    table: usize,
    offset: u32,
    pitch: u32,
) -> Proof<Vec<u32>> {
    let (wr, pack, np) = shape(fl, table)?;
    let k = fl.k as u32;
    let rings = wr.div_ceil(4) * pack;
    let mut init = b4::simd_twiddles(panel::ROOTS).to_vec();
    let key = init.len() as u32;
    init.reserve(rings as usize * spliff_core::B4_RANK * 1024);
    for tile in b4::key_tiles(rings as usize, 128) {
        panel::append_key(&mut init, &tile);
    }
    let images = init.len() as u32;
    let ntt = images + k * IMAGE;
    let stripe = (ARENA_WORDS.saturating_sub(ntt).min(panel::STRIPE_WORDS) / (512 * k)).min(rings);
    if stripe == 0 {
        return Err(Layout);
    }
    gpu.upload(0, &init);
    let mut result = Vec::with_capacity((np.div_ceil(pack) * k * IMAGE) as usize);
    for group in 0..np.div_ceil(pack) {
        gpu.begin(0..if group == 0 { images } else { 0 }, 0..0)
            .map_err(failure)?;
        gpu.stamp(1);
        Plan::commit_columns(
            gpu,
            [
                offset,
                rings * 8,
                ntt,
                0,
                key,
                images,
                0,
                0,
                0,
                0,
                k,
                0,
                rings,
                k,
                pitch,
                pack,
                np,
                group,
                0,
            ],
            k,
            stripe,
        );
        let range = images..ntt;
        gpu.finish(range.clone()).map_err(failure)?;
        for ring in gpu.read(range).chunks_exact(512) {
            result.extend(ring.iter().step_by(2));
            result.extend(ring.iter().skip(1).step_by(2));
        }
    }
    Ok(result)
}

pub fn encode(xs: impl Iterator<Item = u64>) -> Vec<u32> {
    xs.flat_map(|x| [x as u32, (x >> 32) as u32]).collect()
}
pub fn decode(v: &[u32]) -> u64 {
    u64::from(v[0]) | (u64::from(v[1]) << 32)
}

impl ResidentFold for State<'_> {
    fn tree_batch(
        &mut self,
        key: Option<&[[u64; 128]]>,
        digits: &[[i16; 64]],
    ) -> Proof<Vec<[[u64; 128]; S1_RANK]>> {
        self.cache.batch(&mut self.gpu, key, digits)
    }

    fn supports_b4_w0(&self) -> bool {
        self.b4 && self.gpu.int64 && self.gpu.privacy == PrivacyMode::ZkStructuralZeroSkip
    }

    fn retain_b4_yg(&mut self) {
        self.cache.select_yg(self.fl.ygz_total);
    }

    fn retain_w0(&mut self, source: W0Source) {
        let len = match source {
            W0Source::C => self.fl.c_total,
            W0Source::Z => self.fl.z_total,
        };
        self.cache.select(source, len);
    }

    fn finish_w0<'a>(mut self: Box<Self>) -> Option<Box<dyn W0Contraction + 'a>>
    where
        Self: 'a,
    {
        self.cache.detach(self.engine, self.gpu.privacy)
    }

    fn b4_images(&mut self) -> Proof<Vec<u32>> {
        self.b4_table_images(0)
    }

    fn b4_table_images(&mut self, table: usize) -> Proof<Vec<u32>> {
        if !self.b4 {
            return Err(Unsupported);
        }
        self.cache.invalidate();
        let t = self.tables.get(table).ok_or(Layout)?;
        let images = stacked(&mut self.gpu, self.fl, table, t.offset, t.pitch)?;
        if self.split[table].is_none() {
            let (_, pack, panels) = shape(self.fl, table)?;
            let key = crate::quotient::Key::prepare(&mut self.gpu, t.width, pack, panels);
            self.gpu.bind_aux(self.trace.as_ref());
            self.split[table] = key?;
        }
        Ok(images)
    }

    fn b4_contractions(&mut self, z: &[FoldRow]) -> Proof<Vec<[spliff_core::B4Ring; 2]>> {
        self.b4_table_contractions(0, z)
    }

    fn b4_table_contractions(
        &mut self,
        table: usize,
        z: &[FoldRow],
    ) -> Proof<Vec<[spliff_core::B4Ring; 2]>> {
        self.cache.invalidate();
        let key = self
            .split
            .get_mut(table)
            .ok_or(Layout)?
            .take()
            .ok_or(Unsupported)?;
        let result = key.contract(&mut self.gpu, z);
        self.gpu.bind_aux(self.trace.as_ref());
        self.gpu.release(key.buffer).map_err(failure)?;
        result
    }
    fn link_words(&mut self, t: usize, indices: &[u32]) -> Proof<Vec<u64>> {
        self.cache.invalidate();
        let table = self.tables.get(t).ok_or(Layout)?;
        let wr = self.fl.w_rings[t];
        if indices.len() > wr || indices.iter().any(|&i| i as usize >= wr) {
            return Err(Layout);
        }
        let selected = indices.len() as u32;
        let n = self.fl.p_cnt[t] * self.fl.k * indices.len();
        let gpu = &mut self.gpu;
        let mut out = Vec::with_capacity(n);
        gpu.upload(0, indices);
        for first in (0..n).step_by(1 << 22) {
            let count = (n - first).min(1 << 22) as u32;
            gpu.begin(0..selected, 0..0).map_err(failure)?;
            gpu.stamp(1);
            gpu.dispatch(
                device::GATHER,
                &[table.offset, table.pitch, selected, first as u32, count],
                count.div_ceil(128),
                1,
            );
            let dst = selected.next_multiple_of(2);
            let range = dst..dst + count * 2;
            gpu.finish(range.clone()).map_err(failure)?;
            out.extend(gpu.read(range).chunks_exact(2).map(decode));
        }
        Ok(out)
    }
    fn project(&mut self, j: &TensorBin1) -> Proof<(Vec<i32>, Vec<u64>)> {
        self.cache.invalidate();
        if TensorBin1::dimensions(self.fl.log_j) != Some((j.l1, j.l2, j.l3))
            || j.s1.len() != BIN1_R << j.l1
            || j.s2.len() != BIN1_R << j.l2
            || j.b3.len() != BIN1_R << j.l3
        {
            return Err(Layout);
        }
        fn append_bytes(out: &mut Vec<u32>, v: &[i8]) {
            out.extend(v.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(b.map(|x| x as u8))));
        }
        let tail = if j.l3 >= 5 { j.b3.len() / 16 } else { j.b3.len() / 4 };
        let mut init = Vec::with_capacity((j.s1.len() + j.s2.len()) / 4 + tail);
        append_bytes(&mut init, &j.s1);
        let s2 = init.len() as u32;
        append_bytes(&mut init, &j.s2);
        let b3 = init.len() as u32;
        if j.l3 >= 5 {
            for v in j.b3.chunks_exact(32) {
                let mut masks = [0u32; 2];
                for (i, &s) in v.iter().enumerate() {
                    if s != 0 {
                        masks[usize::from(s < 0)] |= 1 << i;
                    }
                }
                init.extend(masks);
            }
        } else {
            append_bytes(&mut init, &j.b3);
        }
        let gpu = &mut self.gpu;
        let k = self.fl.k as u32;
        let rows = BIN1_R as u32;
        let y = init.len() as u32;
        let gram = y + 2 * k * rows;
        let support = gram + k * (k + 1);
        gpu.upload(0, &init);
        gpu.begin(0..y, y..gram).map_err(failure)?;
        gpu.stamp(1);
        for (t, table) in self.tables.iter().enumerate() {
            let total = self.fl.w_rings[t] as u32 * 2;
            // Positive/negative masks fill a bounded stripe. Each pass
            // accumulates into the same signed 64-bit column projection.
            let stripe = (ARENA_WORDS - support - rows) / (2 * rows);
            let slices = (0..self.fl.p_cnt[t]).flat_map(|panel| {
                (0..total).step_by(stripe as usize).map(move |first| (panel, first))
            });
            for (panel, first) in slices {
                let words = stripe.min(total - first);
                let neg = support + words * rows;
                // Split the 38-bit coordinate before narrowing to shader words.
                let base = self.fl.j_base(t, panel) + u64::from(first) * 32;
                let inner_bits = j.l2 + j.l3;
                let outer = (base >> inner_bits) as u32;
                let inner = ((base & ((1 << inner_bits) - 1)) >> 5) as u32;
                gpu.dispatch(
                    device::TENSOR,
                    &[
                        j.l1 as u32,
                        j.l2 as u32,
                        j.l3 as u32,
                        s2,
                        b3,
                        inner,
                        words,
                        rows,
                        support,
                        neg,
                        outer,
                    ],
                    rows,
                    1,
                );
                gpu.barrier();
                let w = table.offset + panel as u32 * k * table.pitch + first;
                gpu.dispatch(
                    device::GRAM_BIN1,
                    &[
                        w,
                        table.pitch,
                        support,
                        neg,
                        0,
                        y,
                        k,
                        rows,
                        words,
                        0,
                        0,
                        0,
                        0,
                        0,
                        1,
                    ],
                    k / 16,
                    rows / 16,
                );
                gpu.barrier();
            }
        }
        gpu.load(self.trace.as_ref().ok_or(Layout)?, 0..k * (k + 1), gram);
        gpu.finish(y..support).map_err(failure)?;
        let vals = gpu
            .read(y..gram)
            .chunks_exact(2)
            .map(|v| i32::try_from(decode(v) as i64).map_err(|_| InvalidRow))
            .collect::<Proof<_>>()?;
        let g = gpu
            .read(gram..support)
            .chunks_exact(2)
            .map(decode)
            .collect();
        Ok((vals, g))
    }
    fn fold(&mut self, alpha: &[FoldRow]) -> Proof<Vec<Vec<FoldRow>>> {
        self.cache.invalidate();
        let gpu = &mut self.gpu;
        let k = self.fl.k as u32;
        if alpha.len() != k as usize || alpha.iter().flatten().any(|v| !(-127..=127).contains(v)) {
            return Err(Layout);
        }
        let mut init = Vec::with_capacity(9 * alpha.len() / 2);
        for pair in 0..9 {
            for chunk in alpha.chunks_exact(4) {
                for j in 0..2 {
                    init.push(panel::biased_alpha(std::array::from_fn(|i| {
                        chunk[i][pair * 2 + j] as i8
                    })));
                }
            }
        }
        let invalid = init.len() as u32;
        let planes = invalid + 1;
        gpu.upload(0, &init);
        let mut result = Vec::with_capacity(self.tables.len());
        for (t, table) in self.tables.iter().enumerate() {
            // A wide panel needs 9 output words and K/32 planes per
            // wire. Split on whole 256-bit tiles while keeping the
            // original pitch. Finish every stripe before the next panel.
            let limit = ((ARENA_WORDS - planes) / (k / 32 + 9)) & !255;
            let stripe = table.width.min(limit);
            let z = planes + stripe * (k / 32);
            let batch = ((ARENA_WORDS - z) / (9 * stripe)).min(64) as usize;
            debug_assert!(batch == 1 || stripe == table.width);
            let np = self.fl.p_cnt[t];
            let mut rows = Vec::with_capacity(np * table.width as usize);
            let slices = (0..np).step_by(batch).flat_map(|first| {
                (0..table.width).step_by(stripe as usize).map(move |off| (first, off))
            });
            for (first, off) in slices {
                let width = stripe.min(table.width - off);
                let count = (np - first).min(batch) as u32;
                gpu.begin(0..invalid, invalid..planes).map_err(failure)?;
                gpu.stamp(1);
                for i in 0..count {
                    let src = table.offset + (first as u32 + i) * k * table.pitch + off / 32;
                    gpu.dispatch(
                        device::TRACE_BITSLICE,
                        &[6, width, k, 1, 0, gpu.zero_skip(), table.pitch, 0, planes, src],
                        width.div_ceil(256) * 2,
                        k / 32,
                    );
                    gpu.barrier();
                    gpu.dispatch(
                        device::FOLD_INT8,
                        &[
                            planes,
                            k,
                            0,
                            invalid,
                            z + 9 * i * width,
                            width,
                            0,
                            0,
                            0,
                            0,
                            1,
                            gpu.zero_skip(),
                        ],
                        width.div_ceil(128),
                        3,
                    );
                    gpu.barrier();
                }
                gpu.copy_download(invalid..planes);
                let range = z..z + count * 9 * width;
                gpu.finish(range.clone()).map_err(failure)?;
                if gpu.read(invalid..planes)[0] != 0 {
                    return Err(InvalidRow);
                }
                let base = rows.len();
                rows.resize(base + (count * width) as usize, [0i16; 18]);
                rows[base..]
                    .par_iter_mut()
                    .with_min_len(2048)
                    .zip(gpu.read(range).par_chunks_exact(9))
                    .for_each(|(dst, src)| {
                        for (pair, &word) in dst.chunks_exact_mut(2).zip(src) {
                            pair[0] = word as i16;
                            pair[1] = (word >> 16) as i16;
                        }
                    });
            }
            result.push(rows);
        }
        Ok(result)
    }
    fn images(&mut self, key: &[Ring60]) -> Proof<Vec<Vec<Ring60>>> {
        if !self.gpu.int64 {
            return Err(Unsupported);
        }
        if key.len() != S1_RANK * S1_BLOCK {
            return Err(Layout);
        }
        self.cache.invalidate();
        let key_freqs: Vec<u32> = key
            .par_iter()
            .flat_map_iter(|ring| {
                let mut r = *ring;
                spliff_core::field::transform_ring60(&mut r, false);
                let spec = spliff_core::field::ntt16::forward(&r);
                spec.into_iter().flat_map(|x| [x as u32, (x >> 32) as u32])
            })
            .collect();
        let key_words = key_freqs.len() as u32;
        let gpu = &mut self.gpu;
        // PM60 mode bit 0 selects the pass, bit 1 permits zero skips.
        let mode = gpu.zero_skip() << 1;
        gpu.upload(0, &key_freqs);
        let mut uploaded_key = false;
        let mut result = Vec::with_capacity(self.tables.len());
        for (t, table) in self.tables.iter().enumerate() {
            let k = self.fl.k as u32;
            let np = self.fl.p_cnt[t] as u32;
            let wr = self.fl.w_rings[t] as u32;
            let pack = self.fl.c_pack[t] as u32;
            let rows = np.div_ceil(pack) * k;
            let sb_cnt = self.fl.sb_cnt[t];
            let mut out = vec![[0u64; 64]; sb_cnt * S1_RANK * rows as usize];
            for sb in 0..sb_cnt as u32 {
                let cols = (wr * pack - S1_BLOCK as u32 * sb).min(S1_BLOCK as u32);
                let per_row = cols * 256 + S1_RANK as u32 * 128;
                let tile_rows = ((ARENA_WORDS - key_words) / per_row).clamp(1, 8192);
                for first in (0..rows).step_by(tile_rows as usize) {
                    let n = (rows - first).min(tile_rows);
                    let spec_base = key_words;
                    let out_base = spec_base + n * cols * 256;
                    let upload_end = if !uploaded_key {
                        uploaded_key = true;
                        key_words
                    } else {
                        0
                    };
                    gpu.begin(0..upload_end, 0..0).map_err(failure)?;
                    gpu.stamp(1);
                    gpu.dispatch(
                        device::PM60,
                        &[
                            table.offset,
                            table.pitch,
                            wr,
                            k,
                            np,
                            pack,
                            first,
                            sb,
                            cols,
                            spec_base,
                            out_base,
                            mode,
                        ],
                        cols,
                        n,
                    );
                    gpu.barrier();
                    gpu.dispatch(
                        device::PM60,
                        &[
                            table.offset,
                            table.pitch,
                            wr,
                            k,
                            np,
                            pack,
                            first,
                            sb,
                            cols,
                            spec_base,
                            out_base,
                            mode | 1,
                        ],
                        n,
                        S1_RANK as u32,
                    );
                    let range = out_base..out_base + n * S1_RANK as u32 * 128;
                    gpu.finish(range.clone()).map_err(failure)?;
                    let raw = gpu.read(range);
                    for rank in 0..S1_RANK {
                        let dst = &mut out[((sb as usize * S1_RANK + rank) * rows as usize
                            + first as usize)..][..n as usize];
                        let src = &raw[rank * n as usize * 128..][..n as usize * 128];
                        for (ring, words) in dst.iter_mut().zip(src.chunks_exact(128)) {
                            *ring = std::array::from_fn(|i| decode(&words[2 * i..]));
                        }
                    }
                }
            }
            result.push(out);
        }
        Ok(result)
    }
}
