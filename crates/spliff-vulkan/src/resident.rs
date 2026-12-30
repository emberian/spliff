//! The proof owns packed W and the global Gram triangle across both
//! transcript barriers. Only images, selected link words, Y, G and Z leave.
use crate::{
    device::{self, Gpu, Lease, Storage, ARENA_WORDS},
    panel::{self, Plan, IMAGE},
    trace::Program,
    VulkanRdnaEngine,
};
use rayon::prelude::*;
use spliff_core::{b4, PrivacyMode, Ring60, SrelBundle};
use spliff_prover::{
    stage1::{
        FoldRow, FoldedLayout, ResidentFold, TensorBin1, W0Contraction, W0Source, BIN1_R, S1_BLOCK,
        S1_RANK,
    },
    ProveError::{self, *},
    TableInputStream,
};

pub type Proof<T> = Result<T, ProveError>;

pub fn failure(msg: String) -> ProveError {
    eprintln!("Vulkan standalone failed: {msg}");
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
    fl: &'a FoldedLayout,
    tables: Vec<Table>,
}

impl Drop for State<'_> {
    fn drop(&mut self) {
        let mut storages = self.cache.take_storages();
        if let Some(trace) = self.trace.take() {
            storages.push(trace);
        }
        for slot in 1..=5 {
            self.gpu.bind(slot, None);
        }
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
    _privacy: PrivacyMode,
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
    if fl.log_j > 37
        || fl.w_bits_max < 6
        || fl.p_bits > fl.log_j
        || fl.t_bits > fl.log_j
        || fl.log_j != fl.t_bits + fl.p_bits + fl.w_bits_max
        || nt > 1 << fl.t_bits
    {
        return Err(Unsupported);
    }
    // The host checks exact-one selectors and restricted address windows.
    if s.tables.iter().any(|t| !t.onehot_chunks.is_empty())
        || !s.shout_roms.is_empty()
        || !s.twist_memories.is_empty()
        || s.hotwire.as_ref().is_some_and(|h| !h.regions.is_empty())
    {
        return Err(Unsupported);
    }
    let mut plans = Vec::new();
    let mut tables = Vec::new();
    let gram_words = k * (k + 1);
    let mut len = gram_words;
    for (t, spec) in s.tables.iter().enumerate() {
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
            || np > 1 << fl.p_bits
            || 64 * wr > 1 << fl.w_bits_max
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
        len = len
            .checked_add(np * k * pitch as usize)
            .filter(|&n| n <= u32::MAX as usize / 4)
            .ok_or(Unsupported)?;
        let program = Program::new(spec).map_err(|_| Unsupported)?;
        plans.push(Plan::resident(program, k as u32, fl.has_partial[t]).map_err(|_| Unsupported)?);
    }
    if b4 {
        shape(fl)?;
    }
    let gpu = Lease::new(&engine.gpu).map_err(failure)?;
    if !gpu.int64 && !b4 {
        return Err(Unsupported);
    }
    let storage = gpu.alloc(len).map_err(|_| Unsupported)?;
    let state = State {
        gpu,
        trace: Some(storage),
        fl,
        tables,
        engine,
        b4,
        cache: Default::default(),
    };
    let storage = state.trace.as_ref().unwrap();
    state.gpu.bind(1, Some(storage));
    state.gpu.begin(0..0, 0..gram_words as u32).map_err(failure)?;
    state.gpu.stamp(1);
    state.gpu.store(storage, 0, 0..gram_words as u32);
    state.gpu.finish(0..0).map_err(failure)?;
    let mut public_base = 0usize;
    for (t, plan) in plans.iter_mut().enumerate() {
        let spec = &s.tables[t];
        let ties = spec.public_ties as usize;
        let end = public_base
            .checked_add(fl.n[t] * ties)
            .filter(|&x| x.div_ceil(8) <= statement.len())
            .ok_or(InvalidRow)?;
        let pitch = ties.div_ceil(32);
        let stride = k / 32;
        let words = (ties + spec.num_hints as usize) * stride;
        for first in (0..fl.p_cnt[t]).step_by(plan.batch_size) {
            let count = (fl.p_cnt[t] - first).min(plan.batch_size);
            let rows = (fl.n[t] - first * k).min(count * k);
            let mut input = vec![0; count * words.max(1)];
            let fill = input
                .par_chunks_mut(words.max(1))
                .enumerate()
                .try_for_each(|(i, dst)| {
                    let start = (first + i) * k;
                    let n = (fl.n[t] - start).min(k);
                    let mut public = vec![0; pitch * n];
                    let hints =
                        &mut dst[ties * stride..][..spec.num_hints as usize * n.div_ceil(32)];
                    streams[t].fill_batch(start as u64, n, &mut public, hints);
                    let live = n.div_ceil(32);
                    if live != stride {
                        for j in (0..spec.num_hints as usize).rev() {
                            let from = ties * stride + j * live;
                            let to = (ties + j) * stride;
                            dst.copy_within(from..from + live, to);
                            dst[to + live..to + stride].fill(0);
                        }
                    }
                    if plan.public_words != 0 {
                        // The descriptor pins aligned 256-bit public rows.
                        // Keep these words intact. An earlier table may end
                        // off a byte boundary in the statement.
                        let base = public_base + start * ties;
                        for (j, &word) in public.iter().enumerate() {
                            let pos = base + 32 * j;
                            let bytes = &statement[pos / 8..];
                            let mut expected = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                            if pos % 8 != 0 {
                                expected = (expected >> (pos % 8))
                                    | (u32::from(bytes[4]) << (32 - pos % 8));
                            }
                            if word != expected {
                                return Err(InvalidRow);
                            }
                        }
                        dst[..public.len()].copy_from_slice(&public);
                        return Ok(());
                    }
                    for row in 0..n {
                        for j in 0..ties {
                            let bit = public[row * pitch + j / 32] >> (j % 32) & 1;
                            let pos = public_base + (start + row) * ties + j;
                            if bit as u8 != statement[pos / 8] >> (pos % 8) & 1 {
                                return Err(InvalidRow);
                            }
                            dst[j * stride + row / 32] |= bit << (row % 32);
                        }
                    }
                    Ok(())
                });
            if let Err(err) = fill {
                device::wipe_host(&mut input);
                return Err(err);
            }
            let offset = state.tables[t].offset + (first * k) as u32 * state.tables[t].pitch;
            let ok = plan.keep(
                &state.gpu,
                storage,
                offset,
                &input[..count * words],
                rows as u32,
            );
            device::wipe_host(&mut input);
            if !ok.map_err(failure)? {
                return Err(InvalidRow);
            }
        }
        public_base = end;
    }
    Ok(Box::new(state))
}

fn shape(fl: &FoldedLayout) -> Proof<(u32, u32, u32)> {
    check_k(fl.k)?;
    let ([wr], [pack], [np]) = (
        fl.w_rings.as_slice(),
        fl.c_pack.as_slice(),
        fl.p_cnt.as_slice(),
    ) else {
        return Err(Layout);
    };
    if !(1..=512).contains(wr) || !(1..=64).contains(np) || *pack != np.next_power_of_two().min(32)
    {
        return Err(Layout);
    }
    Ok((*wr as u32, *pack as u32, *np as u32))
}

pub fn packed(engine: &VulkanRdnaEngine, fl: &FoldedLayout, words: &[u64]) -> Proof<Vec<u32>> {
    let (wr, _, np) = shape(fl)?;
    if words.len() != np as usize * fl.k * wr as usize {
        return Err(Layout);
    }
    let gpu = Lease::new(&engine.gpu).map_err(failure)?;
    let storage = gpu.alloc(words.len() * 2).map_err(|_| Unsupported)?;
    let result = (|| {
        gpu.bind(1, Some(&storage));
        for (i, chunk) in words.chunks(1 << 21).enumerate() {
            let mut raw = encode(chunk.iter().copied());
            let n = raw.len() as u32;
            gpu.upload(0, &raw);
            device::wipe_host(&mut raw);
            gpu.begin(0..n, 0..0).map_err(failure)?;
            gpu.stamp(1);
            gpu.store(&storage, (i as u32) << 22, 0..n);
            gpu.finish(0..0).map_err(failure)?;
        }
        stacked(&gpu, fl, 0, 2 * wr)
    })();
    gpu.bind(1, None);
    let released = gpu.release(storage);
    let out = result?;
    released.map_err(failure)?;
    Ok(out)
}

fn stacked(gpu: &Gpu, fl: &FoldedLayout, offset: u32, pitch: u32) -> Proof<Vec<u32>> {
    let (wr, pack, np) = shape(fl)?;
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
    let mut result = Vec::new();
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
        self.cache.batch(&self.gpu, key, digits)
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
        self.cache.detach(self.engine)
    }

    fn b4_images(&mut self) -> Proof<Vec<u32>> {
        // B4 skips the generic retention hint because lookup re-enters
        // the queue. The detached cache owns only allocations, no lease.
        self.retain_w0(W0Source::C);
        self.cache.invalidate();
        let [t] = self.tables.as_slice() else {
            return Err(Layout);
        };
        stacked(&self.gpu, self.fl, t.offset, t.pitch)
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
        let gpu = &self.gpu;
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
            let range = selected..selected + count * 2;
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
        let mut init = Vec::new();
        let bytes = |v: &[i8]| {
            v.chunks_exact(4)
                .map(|b| u32::from_le_bytes(std::array::from_fn(|i| b[i] as u8)))
                .collect::<Vec<_>>()
        };
        init.extend(bytes(&j.s1));
        let s2 = init.len() as u32;
        init.extend(bytes(&j.s2));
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
            init.extend(bytes(&j.b3));
        }
        let gpu = &self.gpu;
        let k = self.fl.k as u32;
        let rows = BIN1_R as u32;
        let y = init.len() as u32;
        let gram = y + 2 * k * rows;
        let support = gram + k * (k + 1);
        gpu.upload(0, &init);
        gpu.begin(0..y, y..gram).map_err(failure)?;
        gpu.stamp(1);
        for (t, table) in self.tables.iter().enumerate() {
            let words = self.fl.w_rings[t] as u32 * 2;
            let neg = support + words * rows;
            if neg + words * rows + rows > ARENA_WORDS {
                return Err(Layout);
            }
            for panel in 0..self.fl.p_cnt[t] {
                let base = (self.fl.j_base(t, panel) >> 5) as u32;
                gpu.dispatch(
                    device::TENSOR,
                    &[
                        j.l1 as u32,
                        j.l2 as u32,
                        j.l3 as u32,
                        s2,
                        b3,
                        base,
                        words,
                        rows,
                        support,
                        neg,
                    ],
                    rows,
                    1,
                );
                gpu.barrier();
                let w = table.offset + panel as u32 * k * table.pitch;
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
        if self.b4 {
            self.retain_w0(W0Source::Z);
        }
        let gpu = &self.gpu;
        let k = self.fl.k as u32;
        if alpha.len() != k as usize || alpha.iter().flatten().any(|v| !(-127..=127).contains(v)) {
            return Err(Layout);
        }
        let mut init = Vec::new();
        for pair in 0..9 {
            for chunk in alpha.chunks_exact(4) {
                for j in 0..2 {
                    init.push(u32::from_le_bytes(std::array::from_fn(|i| {
                        chunk[i][pair * 2 + j] as u8
                    })));
                }
            }
        }
        let invalid = init.len() as u32;
        let planes = invalid + 1;
        gpu.upload(0, &init);
        let mut result = Vec::new();
        for (t, table) in self.tables.iter().enumerate() {
            let width = table.width;
            let z = planes + width * (k / 32);
            let batch = ((ARENA_WORDS - z) / (9 * width)).min(64) as usize;
            let np = self.fl.p_cnt[t];
            let mut rows = Vec::with_capacity(np * width as usize);
            for first in (0..np).step_by(batch) {
                let count = (np - first).min(batch) as u32;
                gpu.begin(0..invalid, invalid..planes).map_err(failure)?;
                gpu.stamp(1);
                for i in 0..count {
                    let src = table.offset + (first as u32 + i) * k * table.pitch;
                    gpu.dispatch(
                        device::TRACE_BITSLICE,
                        &[6, width, k, 1, 0, 0, 0, 0, planes, src],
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
                        ],
                        width.div_ceil(128),
                        9,
                    );
                    gpu.barrier();
                }
                gpu.copy_download(invalid..planes);
                let range = z..z + count * 9 * width;
                gpu.finish(range.clone()).map_err(failure)?;
                if gpu.read(invalid..planes)[0] != 0 {
                    return Err(InvalidRow);
                }
                rows.extend(
                    gpu.read(range)
                        .chunks_exact(9)
                        .map(|v| std::array::from_fn(|j| (v[j / 2] >> (16 * (j % 2))) as i16)),
                );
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
        let gpu = &self.gpu;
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
                let cols = (wr * pack - 512 * sb).min(512);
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
                            0,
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
                            1,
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
