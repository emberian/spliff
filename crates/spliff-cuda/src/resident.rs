//! Proof-local SPLF60 buffers. Hold the session lock and the calling
//! thread's primary context through the challenge-dependent contractions.
use super::*;
use crate::{driver::ContextGuard, CudaAmpereEngine};
use spliff_core::{PrivacyMode, Ring60, SrelBundle};
use spliff_prover::{
    folded::bin1_masks,
    stage1::{
        FoldRow, FoldedLayout, ResidentFold, TensorBin1, W0Contraction, W0Source, BIN1_R, S1_BLOCK,
        S1_RANK,
    },
    ProveError, TableInputStream,
};
use spliff_verify::links::fold::TAU;
use std::sync::MutexGuard;

const _: () = assert!(TAU == 18 && BIN1_R == 768 && S1_BLOCK == 512);
const _: () = assert!(128 * 127 < 1 << 14);
const _: () = assert!(MAX_K * (BIN1_R + MAX_K + 1) <= INPUT_WORDS);

// For c = 8q + r, X^c evaluates to TWISTS[slot]^q * ZETA16^(f*r).
// Both axes of the prepared key are bit-reversed.
static SPECTRUM_BASIS: [[u64; 128]; 64] = {
    use spliff_core::field::{pow60, TWISTS, ZETA16};
    assert!(ZETA16 == 155_081_206_635_847_819);
    let mut powers = [0; 16];
    let mut i = 0;
    while i < 16 {
        powers[i] = pow60(ZETA16, i as u64);
        i += 1;
    }
    let mut basis = [[0; 128]; 64];
    let mut point = 0usize;
    while point < 128 {
        let slot = point / 16;
        let odd = 2 * (slot.reverse_bits() >> (usize::BITS - 3)) + 1;
        assert!(TWISTS[slot] == powers[odd]);
        let f = point.reverse_bits() >> (usize::BITS - 4);
        let mut c = 0;
        while c < 64 {
            basis[c][point] = powers[(odd * (c / 8) + f * (c % 8)) % 16];
            c += 1;
        }
        point += 1;
    }
    basis
};

#[cfg(not(target_family = "wasm"))]
#[test]
fn spectrum_basis_matches_prepared_key() {
    for (c, row) in SPECTRUM_BASIS.iter().enumerate() {
        assert_eq!(*row, spliff_core::field::ntt16::forward_binary(1u64 << c));
    }
}

#[path = "radix4.rs"]
pub(crate) mod radix4;

#[path = "quotient.rs"]
mod quotient;

#[path = "w0.rs"]
mod w0;

type Proof<T> = std::result::Result<T, ProveError>;

struct State<'a> {
    engine: &'a CudaAmpereEngine,
    _context: ContextGuard,
    gpu: MutexGuard<'a, Session>,
    layout: &'a FoldedLayout,
    tables: &'a SrelBundle,
    privacy: PrivacyMode,
    buffers: Vec<DevicePtr>,
    spectrum: Option<DevicePtr>,
    tree_key_loaded: bool,
    w0: w0::Cache,
}

impl Drop for State<'_> {
    // Always release proof-local allocations, even on a failed trace.
    // Keep the scrub flag through the last free and attempt every cleanup.
    fn drop(&mut self) {
        self.gpu.report_intervals("resident");
        let w0 = self.w0.release(&mut self.gpu);
        self.buffers.extend(self.spectrum.take());
        let own = self.gpu.retire_buffers(&self.buffers);
        let scratch = self.gpu.scrub();
        if let Err(msg) = w0.and(scratch).and(own) {
            eprintln!("CUDA standalone fold could not clear device memory: {msg}");
        }
    }
}

fn failure(msg: String) -> ProveError {
    eprintln!("CUDA standalone fold failed: {msg}");
    ProveError::Layout
}

pub(crate) fn trace<'a>(
    engine: &'a CudaAmpereEngine,
    tables: &'a SrelBundle,
    fl: &'a FoldedLayout,
    streams: &[&dyn TableInputStream],
    statement: &[u8],
    privacy: PrivacyMode,
    b4: bool,
) -> Proof<Box<dyn ResidentFold + 'a>> {
    let k = fl.k;
    let (l1, l2, l3) = TensorBin1::dimensions(fl.log_j).ok_or(ProveError::Unsupported)?;
    // The innermost factor must contain whole 64-bit words. Each of
    // its entries needs two mask bits, while the signs use a byte.
    let tensor_bytes = BIN1_R * ((1usize << l1) + (1 << l2) + (1 << l3) / 4);
    if b4 && (tables.tables.len() != 1 || tables.tables[0].num_wires > 32768) {
        return Err(ProveError::Unsupported);
    }
    if !(32..=MAX_K).contains(&k) || !k.is_power_of_two() || l3 < 6 || tensor_bytes > 4 * PLAN_WORDS
    {
        return Err(ProveError::Unsupported);
    }
    let mut plans = Vec::new();
    let mut bytes = 0u64;
    if streams.is_empty()
        || streams.len() != tables.tables.len()
        || fl.n.len() != streams.len()
        || !(6..=fl.log_j).contains(&fl.w_bits_max)
        || fl.p_bits > fl.log_j
        || fl.t_bits > fl.log_j
        || fl.log_j != fl.t_bits + fl.p_bits + fl.w_bits_max
        || streams.len() as u64 > 1u64 << fl.t_bits
        || [
            fl.w_rings.len(),
            fl.p_cnt.len(),
            fl.c_pack.len(),
            fl.has_partial.len(),
            fl.sb_cnt.len(),
        ]
        .iter()
        .any(|&len| len != streams.len())
    {
        return Err(ProveError::Layout);
    }
    for (t, spec) in tables.tables.iter().enumerate() {
        if spec.num_wires as usize > RING_BYTES / size_of::<FoldRow>() {
            return Err(ProveError::Unsupported);
        }
        let n = streams[t].total_rows();
        let wr = (spec.num_wires as usize).div_ceil(64);
        if wr == 0
            || n == 0
            || n > u64::from(u32::MAX)
            || fl.n[t] as u64 != n
            || fl.w_rings[t] != wr
            || wr as u64 > 1u64 << (fl.w_bits_max - 6)
            || fl.p_cnt[t] != fl.n[t].div_ceil(k)
            || fl.p_cnt[t] as u64 > 1u64 << fl.p_bits
            || fl.has_partial[t] != (fl.n[t] % k != 0)
            || fl.c_pack[t] == 0
            || if b4 {
                fl.c_pack[t] != fl.p_cnt[t].next_power_of_two().min(32)
            } else {
                fl.c_pack[t] > (S1_BLOCK / wr).max(1)
            }
            || fl.sb_cnt[t] != wr.div_ceil(S1_BLOCK)
            || fl.j_base(t, fl.p_cnt[t] - 1) + wr as u64 * 64 > 1u64 << fl.log_j
        {
            return Err(ProveError::Layout);
        }
        bytes += fl.p_cnt[t] as u64 * k as u64 * wr as u64 * 8;
        if bytes > (4u64 << 30).min(usize::MAX as u64) || (b4 && fl.p_cnt[t] > 64) {
            return Err(ProveError::Unsupported);
        }
        let plan = Plan::build(spec, 1, k, Work::Resident).map_err(|_| {
            if spec.check_schedule() {
                ProveError::Unsupported
            } else {
                ProveError::InvalidRow
            }
        })?;
        plans.push(plan);
    }
    if tables.tables.iter().any(|t| !t.onehot_chunks.is_empty())
        || !tables.shout_roms.is_empty()
        || !tables.twist_memories.is_empty()
        || tables.hotwire.as_ref().is_some_and(|h| !h.regions.is_empty())
    {
        // Use the verifier's registration of implicit link selectors and
        // shifted address windows as well as explicit one-hot chunks.
        let layout = spliff_verify::links::fold::Layout::for_folded(
            tables,
            fl.n.clone(),
            statement,
            !b4 && k == MAX_K,
        )
        .ok_or(ProveError::Unsupported)?;
        for (t, plan) in plans.iter_mut().enumerate() {
            plan.check_selectors(&layout.chunks[t], &layout.windows, t)
                .map_err(|_| ProveError::Unsupported)?;
        }
    }
    let mut gpu = engine.session.lock().map_err(|_| ProveError::Layout)?;
    let _context = gpu.d.bind().map_err(failure)?;
    gpu.touch(privacy);
    let mut state = State {
        engine,
        gpu,
        _context,
        layout: fl,
        tables,
        privacy,
        buffers: Vec::new(),
        spectrum: None,
        tree_key_loaded: false,
        w0: w0::Cache::default(),
    };
    for t in 0..plans.len() {
        let bytes = fl.p_cnt[t] * k * fl.w_rings[t] * 8;
        let ptr = state
            .gpu
            .d
            .alloc(bytes)
            .map_err(|_| ProveError::Unsupported)?;
        state.buffers.push(ptr);
    }
    match state.run_trace(streams, statement, &plans) {
        Ok(()) => {}
        Err(_) if state.gpu.valid => return Err(ProveError::InvalidRow),
        Err(msg) => return Err(failure(msg)),
    }
    Ok(Box::new(state))
}

// A composite trace is assembled in host memory. Reuse the resident
// gather and key cache without first expanding binary digits to bytes.
pub(crate) fn packed(
    engine: &CudaAmpereEngine,
    fl: &FoldedLayout,
    words: &[u64],
    privacy: PrivacyMode,
) -> Proof<Vec<u32>> {
    let ([wr], [pack], [np]) = (
        fl.w_rings.as_slice(),
        fl.c_pack.as_slice(),
        fl.p_cnt.as_slice(),
    ) else {
        return Err(ProveError::Layout);
    };
    let (wr, pack, np) = (*wr, *pack, *np);
    if !(32..=MAX_K).contains(&fl.k) || !fl.k.is_power_of_two() {
        return Err(ProveError::Unsupported);
    }
    if !(1..=512).contains(&wr)
        || !(1..=64).contains(&np)
        || pack != np.next_power_of_two().min(32)
        || words.len() != np * fl.k * wr
    {
        return Err(ProveError::Layout);
    }
    let mut gpu = engine.session.lock().map_err(|_| ProveError::Layout)?;
    let _ctx = gpu.d.bind().map_err(failure)?;
    let ptr = gpu
        .d
        .alloc(std::mem::size_of_val(words))
        .map_err(|_| ProveError::Unsupported)?;
    gpu.touch(privacy);
    let upload = |gpu: &mut Session| {
        gpu.begin()?;
        gpu.stage_u64s(ptr, [words])?;
        gpu.times.stream_syncs += 1;
        gpu.d.sync(gpu.compute)?;
        gpu.complete();
        Ok(())
    };
    let result = upload(&mut gpu).and_then(|()| stacked_images(&mut gpu, fl, ptr, privacy));
    let own = gpu.retire_buffers(&[ptr]);
    let scratch = gpu.scrub();
    let images = result.map_err(failure)?;
    scratch.and(own).map_err(failure)?;
    Ok(images)
}

fn stacked_images(
    gpu: &mut Session,
    fl: &FoldedLayout,
    src: DevicePtr,
    privacy: PrivacyMode,
) -> Result<Vec<u32>> {
    let pack = fl.c_pack[0] as u32;
    let k = fl.k as u32;
    let wr = fl.w_rings[0] as u32;
    let np = fl.p_cnt[0] as u32;
    let rings = wr.div_ceil(4) * pack;
    if rings == 0 || rings as usize > KEY_BITS / 256 {
        return Err("invalid B4 stack".into());
    }
    let kernel = gpu.d.function(c"splf_stack")?;
    gpu.begin()?;
    gpu.ensure_key(rings as usize * 256)?;
    let live = [u32::MAX; KEY_BITS / 256 / 32];
    let masks = rings.div_ceil(32) as usize;
    gpu.stage_copy(gpu.live, &live[..masks])?;
    gpu.times.upload_bytes += 4 * masks as u64;
    let n = np.div_ceil(pack) * k;
    // The prefix is shared across groups. Stripe columns, never key
    // coordinates, so no partial image needs a second reduction.
    let stripe = (RING_BYTES as u32 / (32 * rings)).min(k) & !31;
    let mut out = Vec::with_capacity(n as usize * CM_WORDS);
    for first in (0..n).step_by(stripe as usize) {
        let count = stripe.min(n - first);
        let words = count * rings * 8;
        gpu.start_interval("splf_stack")?;
        launch!(gpu,@kernel,[words.div_ceil(256),1,1],256,
                    src,gpu.ring,wr,k,np,pack,first,words);
        gpu.end_interval()?;
        gpu.start_interval("b4_commit")?;
        gpu.commit_dense_with_key(
            gpu.ring, rings, count, gpu.serialized, 0, gpu.key,
            privacy == PrivacyMode::ZkStructuralZeroSkip,
        )?;
        gpu.end_interval()?;
        out.extend_from_slice(gpu.read(gpu.serialized, count as usize * CM_WORDS)?);
    }
    gpu.complete();
    Ok(out)
}

// The statement packs live bits contiguously across table boundaries.
// Stream rows pad to u32, so ignore the last word's unused high bits.
fn check_public(statement: &[u8], base: &mut usize, ties: usize, rows: &[u32]) -> bool {
    if ties == 0 {
        return true;
    }
    let stride = ties.div_ceil(32);
    if !rows.len().is_multiple_of(stride) {
        return false;
    }
    let Some(end) = (rows.len() / stride)
        .checked_mul(ties)
        .and_then(|bits| base.checked_add(bits))
    else {
        return false;
    };
    if end.div_ceil(8) > statement.len() {
        return false;
    }
    if *base % 8 == 0 && ties % 32 == 0 {
        let bytes = &statement[*base / 8..end / 8];
        *base = end;
        return rows
            .iter()
            .zip(bytes.chunks_exact(4))
            .all(|(x, b)| x.to_le_bytes().as_slice() == b);
    }
    for row in rows.chunks_exact(stride) {
        for (i, &word) in row.iter().enumerate() {
            let bits = (ties - 32 * i).min(32);
            let next = *base + bits;
            let src = &statement[*base / 8..next.div_ceil(8)];
            let mut buf = [0; 8];
            buf[..src.len()].copy_from_slice(src);
            let expected = (u64::from_le_bytes(buf) >> (*base % 8)) as u32;
            if (word ^ expected) & (u32::MAX >> (32 - bits)) != 0 {
                return false;
            }
            *base = next;
        }
    }
    true
}

#[test]
fn public_words_ignore_padding_but_check_every_live_bit() {
    for offset in 0..8 {
        for ties in [1usize, 7, 8, 31, 32, 33, 64, 67] {
            let end = offset + 3 * ties;
            let mut bytes: Vec<u8> = (0..end.div_ceil(8))
                .map(|i| (i * 173 + 13) as u8)
                .collect();
            let stride = ties.div_ceil(32);
            let mut words = vec![u32::MAX; 3 * stride];
            for row in 0..3 {
                for bit in 0..ties {
                    let j = offset + row * ties + bit;
                    if bytes[j / 8] >> (j % 8) & 1 == 0 {
                        words[row * stride + bit / 32] &= !(1 << (bit % 32));
                    }
                }
            }
            let mut base = offset;
            assert!(check_public(&bytes, &mut base, ties, &words));
            assert_eq!(base, end);
            base = offset;
            if stride > 1 {
                assert!(!check_public(&bytes, &mut base, ties, &words[1..]));
            }
            assert!(!check_public(&bytes[..bytes.len() - 1], &mut base, ties, &words));
            bytes[(end - 1) / 8] ^= 1 << ((end - 1) % 8);
            base = offset;
            assert!(!check_public(&bytes, &mut base, ties, &words));
        }
    }
}

impl State<'_> {
    fn run_trace(
        &mut self,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        plans: &[Plan],
    ) -> Result<()> {
        let gpu = &mut *self.gpu;
        let fl = self.layout;
        let k = fl.k as u32;
        gpu.begin()?;
        let rows_fn = gpu.d.function(c"splf_rows")?;
        let gram_fn = gpu.d.function(c"splf_gram_u64")?;
        gpu.d.clear(gpu.compute, gpu.gram, fl.k * (fl.k + 1) * 4)?;
        gpu.d.clear(gpu.compute, gpu.invalid, 4)?;
        gpu.times = KernelTimes::default();
        let mut public_base = 0;
        for (t, plan) in plans.iter().enumerate() {
            let spec = &self.tables.tables[t];
            let wr = fl.w_rings[t] as u32;
            let partial = u32::from(fl.has_partial[t]);
            let ties = spec.public_ties as usize;
            let stride = ties.div_ceil(32);
            let mut public = vec![0; stride * fl.k * plan.batch];
            gpu.setup_copy(gpu.program, &plan.data)?;
            gpu.times.upload_bytes += 4 * plan.data.len() as u64;
            for p in (0..fl.p_cnt[t]).step_by(plan.batch) {
                let count = plan.batch.min(fl.p_cnt[t] - p);
                let start = p * fl.k;
                let n = (fl.n[t] - start).min(count * fl.k);
                gpu.enqueue(
                    plan,
                    Source::Table(spec, streams[t]),
                    start as u64,
                    n as u32,
                    &[0; 32],
                    p,
                    count,
                    &mut public,
                    None,
                )?;
                // check_schedule prevents any later write to a public wire.
                if !check_public(statement, &mut public_base, ties, &public[..n * stride]) {
                    // Settle both input queues before allowing another proof.
                    gpu.read(gpu.invalid, 1)?;
                    gpu.complete();
                    return Err("public wire mismatch or short statement".into());
                }
                let dest = self.buffers[t] + (start * fl.w_rings[t] * 8) as u64;
                let words = count as u32 * k * wr;
                let v = gpu.ring + 4 * u64::from(plan.words) * count as u64 * u64::from(k);
                gpu.start_interval("splf_rows")?;
                launch!(gpu, @rows_fn, [words.div_ceil(256),1,1],256,
                        gpu.ring,dest,plan.words,wr,words);
                gpu.end_interval()?;
                gpu.start_interval("splf_gram_u64")?;
                launch!(gpu, @gram_fn, [k/32,k/32,count as u32],128,
                        gpu.ring,v,gpu.gram,k,plan.words,plan.vwords,plan.wires,partial);
                gpu.end_interval()?;
            }
        }
        let invalid = gpu.read(gpu.invalid, 1)?[0];
        gpu.complete();
        if invalid != 0 {
            return Err("invalid affine row or selector".into());
        }
        Ok(())
    }

    fn gather(&mut self, t: usize, indices: &[u32]) -> Result<Vec<u64>> {
        let ptr = *self.buffers.get(t).ok_or("missing link table")?;
        let fl = self.layout;
        let stride = fl.w_rings[t] as u32;
        if indices.len() > stride as usize || indices.iter().any(|&i| i >= stride) {
            return Err("invalid link word index".into());
        }
        let gpu = &mut *self.gpu;
        let gather = gpu.d.function(c"splf_links")?;
        let n = fl.p_cnt[t] * fl.k * indices.len();
        let selected = indices.len() as u32;
        let mut out = Vec::with_capacity(n);
        gpu.begin()?;
        gpu.stage_copy(gpu.program, indices)?;
        gpu.times.upload_bytes += 4 * indices.len() as u64;
        for first in (0..n).step_by(RING_BYTES / 8) {
            let count = (n - first).min(RING_BYTES / 8) as u32;
            let first = first as u32;
            gpu.start_interval("splf_links")?;
            launch!(gpu, @gather, [count.div_ceil(256),1,1], 256,
                    ptr, gpu.program, gpu.ring, stride, selected, first, count);
            gpu.end_interval()?;
            let words = gpu.read(gpu.ring, 2 * count as usize)?;
            out.extend(
                words
                    .chunks_exact(2)
                    .map(|x| u64::from(x[0]) | (u64::from(x[1]) << 32)),
            );
        }
        gpu.complete();
        Ok(out)
    }

    fn commit(&mut self, key: &[Ring60]) -> Result<Vec<Vec<Ring60>>> {
        if key.len() != S1_BLOCK * S1_RANK {
            return Err("wrong key shape".into());
        }
        let gpu = &mut *self.gpu;
        let fl = self.layout;
        let k = fl.k as u32;
        let kernel = gpu.d.function(c"splf_commit")?;
        let dense = u32::from(self.privacy == PrivacyMode::ZkConstantTime);
        gpu.begin()?;
        gpu.stage_u64s(gpu.program, [key.as_flattened()])?;
        let mut out = Vec::new();
        for (t, &w) in self.buffers.iter().enumerate() {
            let wr = fl.w_rings[t] as u32;
            let np = fl.p_cnt[t] as u32;
            let pack = fl.c_pack[t] as u32;
            let n = fl.c_panels(t) * fl.k;
            let mut images = Vec::with_capacity(n * fl.sb_cnt[t] * S1_RANK);
            // Batch complete ranks in grid.y. When one rank spans several
            // transfers, finish that rank before starting the next.
            const BATCH: usize = RING_BYTES / size_of::<Ring60>();
            let ranks = (BATCH / n).clamp(1, S1_RANK);
            for sb in 0..fl.sb_cnt[t] as u32 {
                for rank in (0..S1_RANK as u32).step_by(ranks) {
                    let span = ranks.min(S1_RANK - rank as usize);
                    for first in (0..n).step_by(BATCH) {
                        let count = (n - first).min(BATCH) as u32;
                        let first = first as u32;
                        gpu.start_interval("splf_commit")?;
                        launch!(gpu, @kernel, [count.div_ceil(16),span as u32,1],512,
                            w,gpu.program,gpu.ring,wr,k,np,pack,first,count,sb,rank,dense);
                        gpu.end_interval()?;
                        let data = gpu.read(gpu.ring, span * count as usize * 128)?;
                        images.extend(data.chunks_exact(128).map(|v| {
                            std::array::from_fn(|i| {
                                u64::from(v[2 * i]) | (u64::from(v[2 * i + 1]) << 32)
                            })
                        }));
                    }
                }
            }
            out.push(images);
        }
        gpu.complete();
        Ok(out)
    }

    fn tree(
        &mut self,
        key: Option<&[[u64; 128]]>,
        digits: &[[i16; 64]],
    ) -> Result<Vec<[[u64; 128]; S1_RANK]>> {
        const WIDTH: usize = 2048;
        const KEY: usize = WIDTH * S1_RANK;
        const _: () = assert!((KEY + 64) * 128 * 8 <= PROJECTION_BYTES);
        if digits.is_empty()
            || digits.len() % WIDTH != 0
            || digits.len() > 64 * WIDTH
            || key.is_some_and(|k| k.len() != KEY)
        {
            return Err("invalid digit stripe".into());
        }
        let gpu = &mut *self.gpu;
        let ptr = self.spectrum.ok_or("missing spectrum buffer")?;
        let spectrum = gpu.d.function(c"splf_spectrum")?;
        let dot = gpu.d.function(c"splf_tree_dot")?;
        // Keep the prepared key separate from the program scratch used
        // by link gathers, projections, quotient transforms and folds.
        let basis = gpu.projection + (KEY * 128 * 8) as u64;
        gpu.begin()?;
        if let Some(rows) = key {
            gpu.stage_u64s(
                gpu.projection,
                [rows.as_flattened(), SPECTRUM_BASIS.as_flattened()],
            )?;
            self.tree_key_loaded = true;
        }
        let input = self.w0.stripe(gpu.ring, digits.len(), key.is_some())?;
        gpu.stage_digits(input, digits.as_flattened())?;
        let n = digits.len() / WIDTH;
        // One byte per ring. Both kernels run before the next use of program.
        let active = match self.privacy {
            PrivacyMode::ZkStructuralZeroSkip => gpu.program,
            PrivacyMode::ZkConstantTime => 0,
        };
        gpu.start_interval("splf_spectrum")?;
        launch!(gpu,@spectrum,[digits.len() as u32,1,1],128,input,basis,ptr,active);
        gpu.end_interval()?;
        gpu.start_interval("splf_tree_dot")?;
        launch!(gpu,@dot,[n as u32,S1_RANK as u32,1],128,ptr,gpu.projection,gpu.tile,active);
        gpu.end_interval()?;
        let out = gpu
            .read(gpu.tile, n * S1_RANK * 256)?
            .chunks_exact(S1_RANK * 256)
            .map(|row| {
                std::array::from_fn(|k| {
                    std::array::from_fn(|i| {
                        let off = k * 256 + i * 2;
                        u64::from(row[off]) | (u64::from(row[off + 1]) << 32)
                    })
                })
            })
            .collect();
        gpu.complete();
        Ok(out)
    }

    fn yg(&mut self, j: &TensorBin1) -> Result<(Vec<i32>, Vec<u64>)> {
        let gpu = &mut *self.gpu;
        let fl = self.layout;
        let k = fl.k as u32;
        if TensorBin1::dimensions(fl.log_j) != Some((j.l1, j.l2, j.l3))
            || j.s1.len() != BIN1_R << j.l1
            || j.s2.len() != BIN1_R << j.l2
            || j.b3.len() != BIN1_R << j.l3
        {
            return Err("unexpected tensor shape".into());
        }
        let kernel = gpu.d.function(c"splf_project")?;
        let mut data = Vec::with_capacity((j.s1.len() + j.s2.len()) / 4 + j.b3.len() / 16);
        for axis in [&j.s1, &j.s2] {
            // Disjoint inner masks and unit outer signs bound Y by
            // (4 GiB * 8 bits/byte) / K <= 2^30, including partial sums.
            if axis.iter().any(|&x| !(-1..=1).contains(&x)) {
                return Err("invalid Bin1 sign".into());
            }
            data.extend(
                axis.chunks_exact(4)
                    .map(|x| u32::from_le_bytes(std::array::from_fn(|i| x[i] as u8))),
            );
        }
        let mask = gpu.program + (data.len() * 4) as u64;
        for v in bin1_masks(j).into_iter().flatten() {
            data.extend([v as u32, (v >> 32) as u32]);
        }
        gpu.begin()?;
        gpu.stage_copy(gpu.program, &data)?;
        gpu.times.upload_bytes += 4 * data.len() as u64;
        let sparse = u32::from(self.privacy == PrivacyMode::ZkStructuralZeroSkip);
        let s2 = gpu.program + j.s1.len() as u64;
        let (l1, l2, l3) = (j.l1 as u32, j.l2 as u32, j.l3 as u32 - 6);
        let pitch = fl.w_bits_max as u32 - 6;
        for (t, &w) in self.buffers.iter().enumerate() {
            let wr = fl.w_rings[t] as u32;
            let np = fl.p_cnt[t] as u32;
            let table = fl.j_base(t, 0) >> 6;
            gpu.start_interval("splf_project")?;
            launch!(gpu,@kernel,[k,BIN1_R as u32 / 4,1],256,
                    w,gpu.program,s2,mask,gpu.bin,wr,k,np,table,pitch,l1,l2,l3,sparse);
            gpu.end_interval()?;
        }
        let [y, g] = gpu.read_many([
            (gpu.bin, fl.k * BIN1_R),
            (gpu.gram, fl.k * (fl.k + 1)),
        ])?;
        let y = y.iter().map(|&x| x as i32).collect();
        let g = g
            .chunks_exact(2)
            .map(|x| u64::from(x[0]) | (u64::from(x[1]) << 32))
            .collect();
        gpu.complete();
        Ok((y, g))
    }

    fn z(&mut self, alpha: &[FoldRow]) -> Result<Vec<Vec<FoldRow>>> {
        let gpu = &mut *self.gpu;
        let fl = self.layout;
        if alpha.len() != fl.k {
            return Err("unexpected challenge shape".into());
        }
        let kernel = gpu.d.function(c"splf_z")?;
        let k = fl.k as u32;
        let mut bits = vec![0u32; fl.k / 32 * TAU * 8];
        for (a, row) in alpha.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if !(-127..=127).contains(&v) {
                    return Err("invalid Alpha".into());
                }
                for b in 0..8 {
                    bits[(a / 32 * TAU + j) * 8 + b] |= ((v as u32 >> b) & 1) << (a % 32);
                }
            }
        }
        gpu.begin()?;
        gpu.stage_copy(gpu.program, &bits)?;
        gpu.times.upload_bytes += 4 * bits.len() as u64;
        // The narrow fold fits one W0 digit without a device range flag.
        // Wide B4 also uses one digit, but must still check the raw sum.
        let invalid = if k <= 128 {
            0
        } else {
            gpu.d.clear(gpu.compute, gpu.invalid, 4)?;
            gpu.invalid
        };
        let sparse = u32::from(self.privacy == PrivacyMode::ZkStructuralZeroSkip);
        let mut out = Vec::new();
        for (t, &w) in self.buffers.iter().enumerate() {
            let wires = self.tables.tables[t].num_wires;
            let wr = fl.w_rings[t] as u32;
            let batch = RING_BYTES / (size_of::<FoldRow>() * wires as usize);
            let mut table = Vec::with_capacity(fl.p_cnt[t] * wires as usize);
            for p in (0..fl.p_cnt[t]).step_by(batch) {
                let count = batch.min(fl.p_cnt[t] - p) as u32;
                let first = p as u32;
                let tiles = count * wires.div_ceil(32);
                gpu.start_interval("splf_z")?;
                launch!(gpu,@kernel,[tiles.div_ceil(8),1,1],256,
                        w,gpu.program,gpu.ring,wr,wires,k,first,count,invalid,sparse);
                gpu.end_interval()?;
                let last = t + 1 == self.buffers.len() && p + count as usize == fl.p_cnt[t];
                let rows = count as usize * wires as usize;
                let [data, flag] = gpu.read_many([
                    (gpu.ring, rows * (TAU / 2)),
                    (invalid, usize::from(last && invalid != 0)),
                ])?;
                if flag.iter().any(|&v| v != 0) {
                    gpu.complete();
                    return Err("signed fold exceeds i16".into());
                }
                // SAFETY: each little-endian short2 writes one u32. FoldRow
                // is an array of TAU i16s, with weaker alignment and no padding.
                table.extend_from_slice(unsafe {
                    std::slice::from_raw_parts(data.as_ptr().cast::<FoldRow>(), rows)
                });
            }
            out.push(table);
        }
        gpu.complete();
        Ok(out)
    }
}

impl ResidentFold for State<'_> {
    fn b4_contractions(&mut self, z: &[FoldRow]) -> Proof<Vec<[B4Ring; 2]>> {
        quotient::run(self, z)
    }

    fn b4_images(&mut self) -> Proof<Vec<u32>> {
        let [src] = self.buffers.as_slice() else {
            return Err(ProveError::Layout);
        };
        stacked_images(&mut self.gpu, self.layout, *src, self.privacy).map_err(failure)
    }

    fn images(&mut self, key: &[Ring60]) -> Proof<Vec<Vec<Ring60>>> {
        self.commit(key).map_err(failure)
    }
    fn tree_batch(
        &mut self,
        key: Option<&[[u64; 128]]>,
        digits: &[[i16; 64]],
    ) -> Proof<Vec<[[u64; 128]; S1_RANK]>> {
        if key.is_none() && !self.tree_key_loaded {
            return Err(ProveError::Layout);
        }
        if self.spectrum.is_none() {
            self.spectrum = Some(
                self.gpu
                    .d
                    .alloc(128 << 20)
                    .map_err(|_| ProveError::Unsupported)?,
            );
        }
        self.tree(key, digits).map_err(failure)
    }

    fn supports_w0_tree(&self) -> bool {
        true
    }

    fn retain_w0(&mut self, source: W0Source) {
        // Reserve the tree scratch first. A cache miss must leave the
        // regular GPU commitment path available.
        if self.spectrum.is_none() {
            self.spectrum = self.gpu.d.alloc(128 << 20).ok();
            if self.spectrum.is_none() {
                return;
            }
        }
        let len = match source {
            W0Source::C => self.layout.c_total,
            W0Source::Z => self.layout.z_total,
        };
        self.w0.select(&mut self.gpu, source, len);
    }

    fn finish_w0<'a>(mut self: Box<Self>) -> Option<Box<dyn W0Contraction + 'a>>
    where
        Self: 'a,
    {
        self.w0.detach(self.engine, self.privacy)
    }

    fn link_words(&mut self, t: usize, indices: &[u32]) -> Proof<Vec<u64>> {
        self.gather(t, indices).map_err(failure)
    }
    fn project(&mut self, j: &TensorBin1) -> Proof<(Vec<i32>, Vec<u64>)> {
        self.yg(j).map_err(failure)
    }
    fn fold(&mut self, alpha: &[FoldRow]) -> Proof<Vec<Vec<FoldRow>>> {
        self.z(alpha).map_err(failure)
    }
}
