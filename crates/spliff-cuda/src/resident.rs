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

// Same order and Shoup quotients as field::ntt16. Append the eight
// roots to each prepared key so every stripe can reuse the upload.
const TREE_ROOTS: [[u64; 2]; 8] = {
    use spliff_core::field::{pow60, P60, ZETA16};
    let mut roots = [[0; 2]; 8];
    let mut i = 0usize;
    while i < 8 {
        let exponent = i.reverse_bits() >> (usize::BITS - 3);
        let w = pow60(ZETA16, exponent as u64);
        roots[i] = [w, (((w as u128) << 64) / P60 as u128) as u64];
        i += 1;
    }
    roots
};

// The program arena is idle during tree commitment. Each split writes
// just one reduced dot per rank and frequency, independent of ring count.
const TREE_COLUMNS: usize = 128;
const TREE_WORDS: usize = S1_RANK * 256;
const _: () = assert!(S1_RANK == 12 && TREE_COLUMNS <= 256);

#[test]
fn tree_roots_match_prepared_key() {
    use spliff_core::field::{mul60, ntt16::forward_binary, P60, TWISTS};
    let x = forward_binary(2);
    for (i, &[w, q]) in TREE_ROOTS.iter().enumerate() {
        assert_eq!(w, x[2 * i]);
        assert_eq!(
            TREE_ROOTS[4 + i / 2][0],
            if i % 2 == 0 {
                TWISTS[i]
            } else {
                P60 - TWISTS[i]
            }
        );
        for a in [0, 1, P60 - 1, 7 * P60, u64::MAX] {
            let hi = ((q as u128 * a as u128) >> 64) as u64;
            let r = a.wrapping_mul(w).wrapping_sub(hi.wrapping_mul(P60));
            assert!(r < 2 * P60);
            assert_eq!(r % P60, mul60(a % P60, w));
        }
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
    tree_key_loaded: bool,
    rollout_owns_scratch: bool,
    w0: w0::Cache,
}

impl Drop for State<'_> {
    // Always release proof-local allocations, even on a failed trace.
    // Keep the scrub flag through the last free and attempt every cleanup.
    fn drop(&mut self) {
        self.gpu.report_intervals("resident");
        let w0 = self.w0.release(&mut self.gpu);
        let own = self.gpu.retire_buffers(&self.buffers);
        let scratch = if self.rollout_owns_scratch && own.is_ok() {
            Ok(())
        } else {
            self.gpu.scrub()
        };
        if let Err(msg) = w0.and(scratch).and(own) {
            eprintln!("CUDA standalone fold could not clear device memory: {msg}");
        }
    }
}

enum Stripe<'a> {
    Upper(&'a [[i32; 64]]),
    Short(DevicePtr, &'a [[i16; 64]]),
    Byte(&'a [i8]),
}

// The last split clips its loop to the public length, equivalent to
// literal zero padding. Reuse the same key and pinned pages across calls.
fn tree_stripe(
    gpu: &mut Session,
    privacy: PrivacyMode,
    key: Option<&[[u64; 128]]>,
    stripe: Stripe<'_>,
    out: &mut Vec<spliff_prover::stage1::BlockSpectrum>,
) -> Result<()> {
    const WIDTH: usize = 2048;
    const KEY: usize = WIDTH * S1_RANK;
    const SPLITS: usize = WIDTH / TREE_COLUMNS;
    const _: () = assert!(KEY * 128 * 8 + std::mem::size_of_val(&TREE_ROOTS) <= PROJECTION_BYTES);
    const _: () = assert!(64 * SPLITS * TREE_WORDS <= PLAN_WORDS);
    const _: () = assert!(64 * TREE_WORDS * 4 <= TREE * 32);
    let sparse = privacy == PrivacyMode::ZkStructuralZeroSkip;
    let (input, rings, packed) = match stripe {
        Stripe::Upper(d) if d.len().is_multiple_of(WIDTH) => (gpu.ring, d.len(), false),
        Stripe::Short(p, d) if d.len().is_multiple_of(WIDTH) => (p, d.len(), false),
        Stripe::Byte(d) if d.len().is_multiple_of(64) => {
            // Preserve the full signed-byte API. Constant-time callers
            // never inspect the witness to select an encoding.
            (
                gpu.ring,
                d.len() / 64,
                sparse && d.iter().all(|&x| (-2..=1).contains(&x)),
            )
        }
        _ => return Err("invalid digit stripe".into()),
    };
    if rings == 0 || rings > 64 * WIDTH || key.is_some_and(|k| k.len() != KEY) {
        return Err("invalid digit stripe".into());
    }
    let dot = gpu
        .d
        .function(if packed { c"digit_tree" } else { c"splf_tree" })?;
    let join = gpu.d.function(c"digit_join")?;
    gpu.begin()?;
    if let Some(rows) = key {
        gpu.stage_u64s(
            gpu.projection,
            [rows.as_flattened(), TREE_ROOTS.as_flattened()],
        )?;
    }
    match stripe {
        Stripe::Upper(d) => gpu.stage_upper(input, d.as_flattened())?,
        Stripe::Short(_, d) => gpu.stage_digits(input, d.as_flattened())?,
        Stripe::Byte(d) if packed => gpu.stage_radix4(input, d)?,
        Stripe::Byte(d) => gpu.stage_bytes(input, d)?,
    }
    let n = rings.div_ceil(WIDTH) as u32;
    let splits = SPLITS as u32;
    gpu.start_interval("splf_tree_dot")?;
    if packed {
        launch!(gpu,@dot,[n,splits,1],128,input,gpu.projection,gpu.program,
                rings as u32,WIDTH as u32,WIDTH as u32,0u64);
    } else {
        let shorts = u32::from(!matches!(stripe, Stripe::Byte(_)));
        launch!(gpu,@dot,[n,splits,1],128,input,gpu.projection,gpu.program,
                rings as u32,u32::from(sparse),shorts);
    }
    launch!(gpu,@join,[n,S1_RANK as u32,1],128,gpu.program,gpu.tile,splits);
    gpu.end_interval()?;
    out.extend(spectra(gpu.read(gpu.tile, n as usize * TREE_WORDS)?));
    gpu.complete();
    Ok(())
}

fn spectra(words: &[u32]) -> impl Iterator<Item = spliff_prover::stage1::BlockSpectrum> + '_ {
    words.chunks_exact(S1_RANK * 256).map(|row| {
        std::array::from_fn(|k| {
            std::array::from_fn(|i| {
                let off = k * 256 + i * 2;
                u64::from(row[off]) | (u64::from(row[off + 1]) << 32)
            })
        })
    })
}

fn failure(msg: String) -> ProveError {
    eprintln!("CUDA standalone fold failed: {msg}");
    ProveError::Layout
}

// The CUDA projection reads whole 64-bit masks. For short tensors (e.g.
// Fibonacci) combine adjacent factors, retaining the same logical index.
fn word_axes(l1: usize, l2: usize, l3: usize) -> (usize, usize, usize) {
    if l3 >= 6 {
        (l1, l2, l3)
    } else if l2 + l3 >= 6 {
        (l1, 0, l2 + l3)
    } else {
        (0, 0, l1 + l2 + l3)
    }
}

fn join_short_axes(j: &TensorBin1) -> TensorBin1 {
    let (l1, l2, l3) = word_axes(j.l1, j.l2, j.l3);
    let mut b3 = Vec::with_capacity(BIN1_R << l3);
    for r in 0..BIN1_R {
        for x in 0..1 << l3 {
            let b = j.b3[(r << j.l3) + (x & ((1 << j.l3) - 1))];
            let m = j.s2[(r << j.l2) + ((x >> j.l3) & ((1 << j.l2) - 1))];
            let a = if l1 == 0 {
                j.s1[(r << j.l1) + (x >> (j.l2 + j.l3))]
            } else {
                1
            };
            b3.push(a * m * b);
        }
    }
    TensorBin1 {
        l1,
        l2,
        l3,
        s1: if l1 == 0 {
            vec![1; BIN1_R]
        } else {
            j.s1.clone()
        },
        s2: vec![1; BIN1_R],
        b3,
    }
}

#[test]
fn short_projection_preserves_tensor_entries() {
    let mut tr = spliff_core::Transcript::new(&[7; 32], &[9; 32]);
    for log_j in 6..18 {
        let j = TensorBin1::new(&mut tr, log_j).unwrap();
        let wide = join_short_axes(&j);
        assert!(wide.l3 >= 6);
        let masks = bin1_masks(&wide);
        for r in [0, 1, BIN1_R - 1] {
            for x in 0..1usize << log_j {
                let ix = (r << log_j) + x;
                let v = j.s1[ix >> (j.l2 + j.l3)]
                    * j.s2[(r << j.l2) + ((x >> j.l3) % (1 << j.l2))]
                    * j.b3[(r << j.l3) + x % (1 << j.l3)];
                let [p, n] = masks[((r << wide.l3) + x % (1 << wide.l3)) / 64];
                let bit = |w: u64| ((w >> (x % 64)) & 1) as i8;
                assert_eq!(v, wide.s1[ix >> wide.l3] * (bit(p) - bit(n)));
            }
        }
    }
}

#[path = "dense.rs"]
pub(crate) mod dense;
#[path = "wide_hints.rs"]
mod wide_hints;

#[derive(Clone, Copy)]
enum Input<'a> {
    Generic(&'a dyn TableInputStream),
    Dense(dense::Batch<'a>),
}

pub(super) fn resident_plans(
    tables: &SrelBundle,
    fl: &FoldedLayout,
    streams: &[u64],
    statement: &[u8],
    b4: bool,
) -> Proof<Vec<Plan>> {
    let k = fl.k;
    let (l1, l2, l3) = TensorBin1::dimensions(fl.log_j).ok_or(ProveError::Unsupported)?;
    let (l1, l2, l3) = word_axes(l1, l2, l3);
    // The innermost factor must contain whole 64-bit words. Each of
    // its entries needs two mask bits, while the signs use a byte.
    let tensor_bytes = BIN1_R * ((1usize << l1) + (1 << l2) + (1 << l3) / 4);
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
        let n = streams[t];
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
                fl.b4_geometry(t).is_none()
            } else {
                fl.c_pack[t] > (S1_BLOCK / wr).max(1)
            }
            || fl.sb_cnt[t] != wr.div_ceil(S1_BLOCK)
            || fl.j_base(t, fl.p_cnt[t] - 1) + wr as u64 * 64 > 1u64 << fl.log_j
        {
            return Err(ProveError::Layout);
        }
        bytes += fl.p_cnt[t] as u64 * k as u64 * wr as u64 * 8;
        if bytes > (4u64 << 30).min(usize::MAX as u64) {
            return Err(ProveError::Unsupported);
        }
        if wide_hints::needed(spec.num_wires, k) {
            plans.push(wide_hints::plan(spec, k)?);
            continue;
        }
        if let Some(plan) = Plan::compiled(tables, k) {
            plans.push(plan);
            continue;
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
        || tables
            .hotwire
            .as_ref()
            .is_some_and(|h| !h.regions.is_empty())
    {
        // Use the verifier's registration of implicit link selectors and
        // shifted address windows as well as explicit one-hot chunks.
        let layout =
            spliff_verify::links::fold::Layout::with_arity(tables, fl.n.clone(), statement, k)
                .ok_or(ProveError::Unsupported)?;
        for (t, plan) in plans.iter_mut().enumerate() {
            plan.check_selectors(&layout.chunks[t], &layout.windows, t)
                .map_err(|_| ProveError::Unsupported)?;
        }
    }
    Ok(plans)
}

#[cfg(feature = "spliff-apps")]
#[test]
fn rv64im_resident_plans() {
    use spliff_apps::rv64im::{execute, rollup};
    use spliff_verify::links::fold::Layout;

    let check = |w: spliff_apps::Witness| {
        let streams = w.streams();
        let n = streams.iter().map(|s| s.total_rows() as usize).collect();
        let l = Layout::for_folded(&w.srel, n, &w.statement, false).unwrap();
        let fl = FoldedLayout::new(&w.srel, &l).unwrap();
        let lengths: Vec<_> = streams.iter().map(|s| s.total_rows()).collect();
        let plans = resident_plans(&w.srel, &fl, &lengths, &w.statement, false).unwrap();
        assert_eq!(plans.len(), streams.len());
    };
    for guest in ["fibonacci", "sha256", "mul_chain50", "mul_chain88"] {
        for rows in [8192, 65536] {
            check(execute(guest, rows).unwrap());
        }
    }
    check(execute("ram_pointer_chase", 131072).unwrap());
    let chain = rollup::Chain::example(1024).unwrap();
    check(rollup::execute(chain).unwrap().witness);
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
    let lengths: Vec<_> = streams.iter().map(|s| s.total_rows()).collect();
    let plans = resident_plans(tables, fl, &lengths, statement, b4)?;
    for (plan, stream) in plans.iter().zip(streams) {
        if wide_hints::needed(plan.wires, fl.k) && stream.packed_words().is_none() {
            return Err(ProveError::Unsupported);
        }
    }
    let inputs: Vec<_> = streams
        .iter()
        .enumerate()
        .map(|(t, &stream)| {
            match stream
                .dense_rows()
                .and_then(|rows| dense::Batch::host(&tables.tables[t], fl.n[t], rows))
            {
                Some(batch) if plans[t].checks == 0 => Input::Dense(batch),
                _ => Input::Generic(stream),
            }
        })
        .collect();
    Ok(trace_inputs(
        engine, tables, fl, &inputs, statement, privacy, &plans,
    )?)
}

fn trace_inputs<'a>(
    engine: &'a CudaAmpereEngine,
    tables: &'a SrelBundle,
    fl: &'a FoldedLayout,
    streams: &[Input<'_>],
    statement: &[u8],
    privacy: PrivacyMode,
    plans: &[Plan],
) -> Proof<Box<State<'a>>> {
    let k = fl.k;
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
        tree_key_loaded: false,
        rollout_owns_scratch: false,
        w0: w0::Cache::default(),
    };
    for t in 0..plans.len() {
        let mut bytes = fl.p_cnt[t] * k * fl.w_rings[t] * 8;
        if wide_hints::needed(plans[t].wires, k) {
            bytes = bytes
                .checked_add(plans[t].words as usize * k * 4)
                .ok_or(ProveError::Size)?;
        }
        let ptr = state
            .gpu
            .d
            .alloc(bytes)
            .map_err(|_| ProveError::Unsupported)?;
        state.buffers.push(ptr);
    }
    match state.run_trace(streams, statement, plans) {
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
    if Some(pack) != spliff_verify::b4_folded::panel_pack(wr, np) || words.len() != np * fl.k * wr {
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
    stack(gpu, fl, src, privacy, None, 0)
}

fn stack(
    gpu: &mut Session,
    fl: &FoldedLayout,
    src: DevicePtr,
    privacy: PrivacyMode,
    digest: Option<&mut [u8; 32]>,
    table: usize,
) -> Result<Vec<u32>> {
    let pack = fl.c_pack[table] as u32;
    let k = fl.k as u32;
    let wr = fl.w_rings[table] as u32;
    let np = fl.p_cnt[table] as u32;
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
    let mut out = Vec::new();
    if digest.is_some() {
        gpu.d.clear(gpu.compute, gpu.seed, 32)?;
    } else {
        out.reserve_exact(n as usize * CM_WORDS);
    }
    for first in (0..n).step_by(stripe as usize) {
        let count = stripe.min(n - first);
        // A final stack may contain far fewer panels than its power-of-two
        // capacity (e.g. 4 of 16). Its trailing public zero polynomials
        // contribute nothing to A W. Use the identical key prefix and keep
        // stripe boundaries, including a stripe spanning two stacks.
        let tail = np % pack;
        let (src, np, pack, offset, rings) = if tail != 0 && first >= n - k {
            let base = u64::from(np - tail) * u64::from(k) * u64::from(wr) * 8;
            (src + base, tail, tail, first % k, wr.div_ceil(4) * tail)
        } else {
            (src, np, pack, first, rings)
        };
        let words = count * rings * 8;
        gpu.start_interval("splf_stack")?;
        launch!(gpu,@kernel,[words.div_ceil(256),1,1],256,
                    src,gpu.ring,wr,k,np,pack,offset,words);
        gpu.end_interval()?;
        gpu.start_interval("b4_commit")?;
        gpu.commit_dense_with_key(
            gpu.ring,
            rings,
            count,
            gpu.serialized,
            0,
            gpu.key,
            privacy == PrivacyMode::ZkStructuralZeroSkip,
        )?;
        gpu.end_interval()?;
        if digest.is_some() {
            gpu.chain_local(gpu.serialized, count * CM_WORDS as u32, first != 0)?;
        } else {
            out.extend_from_slice(gpu.read(gpu.serialized, count as usize * CM_WORDS)?);
        }
    }
    if let Some(dst) = digest {
        gpu.read_local(dst)?;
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
            let mut bytes: Vec<u8> = (0..end.div_ceil(8)).map(|i| (i * 173 + 13) as u8).collect();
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
            assert!(!check_public(
                &bytes[..bytes.len() - 1],
                &mut base,
                ties,
                &words
            ));
            bytes[(end - 1) / 8] ^= 1 << ((end - 1) % 8);
            base = offset;
            assert!(!check_public(&bytes, &mut base, ties, &words));
        }
    }
}

impl State<'_> {
    fn run_trace(&mut self, streams: &[Input<'_>], statement: &[u8], plans: &[Plan]) -> Result<()> {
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
            if wide_hints::needed(plan.wires, fl.k) {
                let Input::Generic(stream) = streams[t] else {
                    return Err("expected packed hints".into());
                };
                let rows = stream.packed_words().ok_or("missing packed hints")?;
                wide_hints::trace(gpu, plan, rows, fl.n[t], self.buffers[t])?;
                continue;
            }
            let batch = match streams[t] {
                Input::Generic(_) => {
                    gpu.setup_copy(gpu.program, &plan.data)?;
                    gpu.times.upload_bytes += 4 * plan.data.len() as u64;
                    plan.batch
                }
                Input::Dense(input) => input.batch(plan),
            };
            let mut public = vec![0; stride * fl.k * batch];
            for p in (0..fl.p_cnt[t]).step_by(batch) {
                let count = batch.min(fl.p_cnt[t] - p);
                let start = p * fl.k;
                let n = (fl.n[t] - start).min(count * fl.k);
                match streams[t] {
                    Input::Dense(input) => input.enqueue(gpu, plan, start, n, count)?,
                    Input::Generic(stream) => gpu.enqueue(
                        plan,
                        Source::Table(spec, stream),
                        start as u64,
                        n as u32,
                        &[0; 32],
                        p,
                        count,
                        &mut public,
                        None,
                    )?,
                }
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
        let gpu = &mut *self.gpu;
        let input = self.w0.stripe(gpu.ring, digits.len(), key.is_some())?;
        let mut out = Vec::new();
        tree_stripe(
            gpu,
            self.privacy,
            key,
            Stripe::Short(input, digits),
            &mut out,
        )?;
        self.tree_key_loaded = true;
        Ok(out)
    }

    fn yg(
        &mut self,
        j: &TensorBin1,
        digest: Option<&mut [u8; 32]>,
    ) -> Result<(Vec<i32>, Vec<u64>)> {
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
        let joined = if j.l3 < 6 {
            if j.s1
                .iter()
                .chain(&j.s2)
                .chain(&j.b3)
                .any(|&x| !(-1..=1).contains(&x))
            {
                return Err("invalid Bin1 sign".into());
            }
            Some(join_short_axes(j))
        } else {
            None
        };
        let j = joined.as_ref().unwrap_or(j);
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
            // The temporary signs fit in the idle trace arena. Keep the
            // projection buffer intact for callers caching a tree key.
            if k >= 64
                && wr.is_multiple_of(2)
                && wr as usize * BIN1_R * 16 <= RING_BYTES
                && sparse == 0
                && dense::shape(&self.tables.tables[t]).is_some()
            {
                let expand = gpu.d.function(c"dense_masks")?;
                let project = gpu.d.function(c"dense_bin1")?;
                for p in 0..np {
                    let offset = table + (u64::from(p) << pitch);
                    let src = w + u64::from(p) * u64::from(k) * u64::from(wr) * 8;
                    launch!(gpu,@expand,[wr.div_ceil(256),BIN1_R as u32,1],256,
                        gpu.program,s2,mask,gpu.ring,wr,offset,l1,l2,l3);
                    launch!(gpu,@project,[k/64,BIN1_R as u32/64,1],128,
                        src,gpu.ring,gpu.bin,2*wr,u32::from(t!=0 || p!=0));
                }
            } else {
                launch!(gpu,@kernel,[k,BIN1_R as u32 / 4,1],256,
                    w,gpu.program,s2,mask,gpu.bin,wr,k,np,table,pitch,l1,l2,l3,sparse);
            }
            gpu.end_interval()?;
        }
        if let Some(dst) = digest {
            gpu.chain_local(gpu.bin, k * BIN1_R as u32, false)?;
            gpu.chain_local(gpu.gram, k * (k + 1), true)?;
            gpu.read_local(dst)?;
            gpu.complete();
            return Ok((vec![], vec![]));
        }
        let [y, g] = gpu.read_many([(gpu.bin, fl.k * BIN1_R), (gpu.gram, fl.k * (fl.k + 1))])?;
        let y = y.iter().map(|&x| x as i32).collect();
        let g = g
            .chunks_exact(2)
            .map(|x| u64::from(x[0]) | (u64::from(x[1]) << 32))
            .collect();
        gpu.complete();
        Ok((y, g))
    }

    fn z(&mut self, alpha: &[FoldRow], norm: bool) -> Result<Vec<Vec<FoldRow>>> {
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
        if norm {
            gpu.stage_digits(gpu.projection, alpha.as_flattened())?;
            gpu.d.clear(gpu.compute, gpu.tile, TAU * 8)?;
            let gram = gpu.d.function(c"dense_gram_norm")?;
            launch!(gpu,@gram,[k,TAU as u32,1],128,gpu.gram,gpu.projection,gpu.tile);
        }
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
            let capacity = RING_BYTES / size_of::<FoldRow>();
            let batch = (capacity / wires as usize).max(1);
            let stripe = (capacity & !31) as u32;
            if norm && wires > stripe {
                return Err("dense norm exceeds the fold arena".into());
            }
            let mut table = Vec::with_capacity(if norm {
                0
            } else {
                fl.p_cnt[t] * wires as usize
            });
            for p in (0..fl.p_cnt[t]).step_by(batch) {
                let count = batch.min(fl.p_cnt[t] - p) as u32;
                let first = p as u32;
                for offset in (0..wires).step_by(stripe as usize) {
                    let width = stripe.min(wires - offset);
                    let tiles = count * width.div_ceil(32);
                    gpu.start_interval("splf_z")?;
                    launch!(gpu,@kernel,[tiles.div_ceil(8),1,1],256,
                        w + u64::from(offset/8),gpu.program,gpu.ring,wr,width,k,first,count,invalid,sparse);
                    gpu.end_interval()?;
                    if norm {
                        let reduce = gpu.d.function(c"dense_norm")?;
                        launch!(gpu,@reduce,[wires.div_ceil(256),count,1],256,gpu.ring,gpu.tile,wires,u32::from(fl.has_partial[t]));
                        continue;
                    }
                    let last = t + 1 == self.buffers.len()
                        && p + count as usize == fl.p_cnt[t]
                        && offset + width == wires;
                    let rows = count as usize * width as usize;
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
            }
            out.push(table);
        }
        if norm {
            let [norms, flag] =
                gpu.read_many([(gpu.tile, 2 * TAU), (invalid, usize::from(invalid != 0))])?;
            if norms.iter().chain(flag).any(|&v| v != 0) {
                gpu.complete();
                return Err("dense Gram norm mismatch or signed fold overflow".into());
            }
        }
        gpu.complete();
        Ok(out)
    }
}

impl ResidentFold for State<'_> {
    fn b4_contractions(&mut self, z: &[FoldRow]) -> Proof<Vec<[B4Ring; 2]>> {
        self.b4_table_contractions(0, z)
    }

    fn b4_table_contractions(&mut self, table: usize, z: &[FoldRow]) -> Proof<Vec<[B4Ring; 2]>> {
        quotient::run(self, table, z)
    }

    fn b4_images(&mut self) -> Proof<Vec<u32>> {
        self.b4_table_images(0)
    }

    fn b4_table_images(&mut self, table: usize) -> Proof<Vec<u32>> {
        let &src = self.buffers.get(table).ok_or(ProveError::Layout)?;
        self.layout.b4_geometry(table).ok_or(ProveError::Layout)?;
        stack(&mut self.gpu, self.layout, src, self.privacy, None, table).map_err(failure)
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
        self.tree(key, digits).map_err(failure)
    }

    fn supports_b4_w0(&self) -> bool {
        self.privacy == PrivacyMode::ZkStructuralZeroSkip
    }

    fn retain_b4_yg(&mut self) {
        self.w0.select_yg(&mut self.gpu, self.layout.ygz_total);
    }

    fn retain_w0(&mut self, source: W0Source) {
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
        self.yg(j, None).map_err(failure)
    }
    fn fold(&mut self, alpha: &[FoldRow]) -> Proof<Vec<Vec<FoldRow>>> {
        self.z(alpha, false).map_err(failure)
    }
}

#[cfg(test)]
#[path = "resident_tests.rs"]
mod resident_tests;
