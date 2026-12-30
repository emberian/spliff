//! Buffers belong to the caller for the duration of each call. No Rust-owned
//! pointers or Vec layouts cross the ABI. Lengths are in bytes unless specified.
use super::*;
use rayon::prelude::*;
use std::{ptr, slice};

unsafe fn bytes<'a>(p: *const u8, n: usize) -> Option<&'a [u8]> {
    if n == 0 {
        return Some(&[]);
    }
    if p.is_null() || n > isize::MAX as usize {
        return None;
    }
    Some(slice::from_raw_parts(p, n))
}

unsafe fn bundle(p: *const u8, n: usize) -> Option<SrelBundle> {
    let b = SrelBundle::decode(bytes(p, n)?)?;
    if b.tables.len() != 1
        || !b.shout_roms.is_empty()
        || !b.twist_memories.is_empty()
        || b.hotwire.is_some()
    {
        return None;
    }
    Some(b)
}

unsafe fn write<T: Copy>(data: &[T], out: *mut T, cap: usize) -> usize {
    if !out.is_null() && cap >= data.len() {
        ptr::copy_nonoverlapping(data.as_ptr(), out, data.len());
    }
    data.len()
}

/// Return required u32 count, or zero on invalid or unsupported input. An
/// undersized output is left untouched. The five header words give wires,
/// hint count, public count, op count and nonlinear row count.
///
/// # Safety
/// Input must be readable for len bytes. If non-null, out must be aligned
/// and independently writable for cap u32 words.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_schedule_v1(
    srel: *const u8,
    len: usize,
    out: *mut u32,
    cap: usize,
) -> usize {
    let Some(b) = bundle(srel, len) else { return 0 };
    let t = &b.tables[0];
    if t.num_wires as usize > MAX_WIDTH {
        return 0;
    }
    let Ok(code) = spliff_vulkan::schedule(t) else {
        return 0;
    };
    let mut data = vec![
        t.num_wires,
        t.num_hints,
        t.public_ties,
        code.len() as u32 / 10,
        0,
    ];
    data.extend(code);
    for r in &t.constraints {
        if r.bilinear().is_some() || !r.wires_in_range(t.num_wires) {
            return 0;
        }
        if let Some((u, v)) = r.mul_pair {
            data[4] += 1;
            data.extend([u, v]);
        }
    }
    write(&data, out, cap)
}

/// Version 2 appends the common signed cone program after the trace
/// schedule. The fifth word counts two-word descriptors before the terms.
///
/// # Safety
/// Same pointer and length contract as spliff_tpu_schedule_v1.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_schedule_v2(
    srel: *const u8,
    len: usize,
    out: *mut u32,
    cap: usize,
) -> usize {
    let Some(b) = bundle(srel, len) else {
        return 0;
    };
    let t = &b.tables[0];
    let Ok(code) = spliff_vulkan::schedule(t) else {
        return 0;
    };
    let Ok(cone) = spliff_cpu::cone::Cone::new(t) else {
        return 0;
    };
    let mut data = vec![
        t.num_wires,
        t.num_hints,
        t.public_ties,
        code.len() as u32 / 10,
        cone.rows.len() as u32,
    ];
    data.extend(code);
    data.extend(cone.encode());
    write(&data, out, cap)
}

/// Verify a receipt with the shared Rust verification key.
///
/// # Safety
/// Inputs must be readable for their indicated byte lengths.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_verify_v1(
    srel: *const u8,
    len: usize,
    statement: *const u8,
    stmt_len: usize,
    receipt: *const u8,
    size: usize,
) -> bool {
    let (Some(b), Some(stmt), Some(proof)) = (
        bundle(srel, len),
        bytes(statement, stmt_len),
        bytes(receipt, size),
    ) else {
        return false;
    };
    valid(&b, stmt, proof)
}

use spliff_core::field::B4_RANK;
use spliff_cpu::panel::{Session, MAX_WIDTH, PROJECTIONS};
const IMAGE_WORDS: usize = B4_RANK * B4_N * 2;
const PRIVACY: PrivacyMode = PrivacyMode::ZkConstantTime;

/// Opaque handle. Holds public metadata and an incremental transcript only.
pub struct TpuJob {
    relation: SrelBundle,
    stmt: Vec<u8>,
    rows: usize,
    pack: usize,
    capacity: usize,
    seed: [u8; 32],
    next: usize,
    digest: spliff_cpu::composite::PanelChain,
    params: Vec<u32>,
    expected_image: Vec<u32>,
    global: Option<Transcript>,
}

/// Create a single-table job, returning null on malformed/unsupported shapes.
/// # Safety
/// Inputs must be readable for their indicated byte lengths. Release a non-null
/// result exactly once using spliff_tpu_free_v1. Never use one job concurrently.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_begin_v1(
    srel: *const u8,
    len: usize,
    statement: *const u8,
    stmt_len: usize,
    rows: usize,
) -> *mut TpuJob {
    let (Some(relation), Some(stmt)) = (bundle(srel, len), bytes(statement, stmt_len)) else {
        return ptr::null_mut();
    };
    let t = &relation.tables[0];
    if t.num_wires as usize > MAX_WIDTH
        || rows == 0
        || rows > i32::MAX as usize / 127
        || spliff_vulkan::schedule(t).is_err()
        || t.constraints.iter().any(|r| !r.wires_in_range(t.num_wires))
    {
        return ptr::null_mut();
    }
    let mut h = blake3::Hasher::new_keyed(&relation.vk_digest());
    h.update(blake3::hash(stmt).as_bytes())
        .update(&0u32.to_le_bytes());
    let seed = *h.finalize().as_bytes();
    let s = Session::new(t, rows as u64, &seed, PRIVACY);
    let pack = s.pack;
    let capacity = s.capacity;
    let mut params = vec![
        pack as u32,
        capacity as u32,
        s.stride as u32,
        PROJECTIONS as u32,
        s.count as u32,
    ];
    for ring in spliff_cpu::panel::key(s.stride / 8) {
        for (a, b) in ring.p1.into_iter().zip(ring.p2) {
            params.extend([a, b]);
        }
    }
    params.extend_from_slice(&s.j);
    params.extend((0..s.count).map(|i| s.beta(i) as u32));
    Box::into_raw(Box::new(TpuJob {
        relation,
        stmt: stmt.to_vec(),
        rows,
        pack,
        capacity,
        seed,
        next: 0,
        digest: spliff_cpu::composite::PanelChain::new(seed),
        params,
        expected_image: vec![0; IMAGE_WORDS],
        global: None,
    }))
}

/// Increase replay panel capacity before the first absorption. The
/// standalone proof uses its own verifier-selected column layout.
/// # Safety
/// Job must be live and exclusive.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_capacity_v1(job: *mut TpuJob, k: usize) -> bool {
    let Some(j) = job.as_mut() else { return false };
    if j.next != 0 || !matches!(k, 256 | 1024) || k < j.capacity {
        return false;
    }
    let count = j.rows.div_ceil(j.pack * k);
    let old = j.params[4] as usize;
    j.params.truncate(j.params.len() - old + count);
    j.params[1] = k as u32;
    j.params[4] = count as u32;
    j.capacity = k;
    true
}

/// Copy public layout, NTT key, J bit planes and panel weights. Return word count.
/// # Safety
/// job must be live, out null or independently writable for cap aligned words.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_params_v1(
    job: *const TpuJob,
    out: *mut u32,
    cap: usize,
) -> usize {
    job.as_ref().map_or(0, |j| write(&j.params, out, cap))
}

/// Absorb column images [column,rank,prime,frequency], Gram, then Bin1, all
/// contiguous little-endian u32. No witness crosses this interface.
/// # Safety
/// job must be live and exclusive, panel readable for len bytes, and alpha
/// independently writable for cols signed bytes.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_absorb_v1(
    job: *mut TpuJob,
    index: usize,
    panel: *const u8,
    len: usize,
    alpha: *mut i8,
    capacity: usize,
) -> bool {
    let (Some(j), Some(data)) = (job.as_mut(), bytes(panel, len)) else {
        return false;
    };
    if index != j.next || index >= j.rows.div_ceil(j.pack * j.capacity) {
        return false;
    }
    let n = (j.rows - index * j.pack * j.capacity).min(j.pack * j.capacity);
    let cols = n.div_ceil(j.pack);
    if alpha.is_null() || capacity < cols || len != 4 * cols * (IMAGE_WORDS + cols + PROJECTIONS) {
        return false;
    }
    let weights = slice::from_raw_parts_mut(alpha, cols);
    let Some(result) = bind_panel(j, index, data, weights) else {
        return false;
    };
    push_panel(j, result);
    true
}

type BoundPanel = ([u8; 32], Vec<i64>);

fn bind_panel(j: &TpuJob, index: usize, data: &[u8], weights: &mut [i8]) -> Option<BoundPanel> {
    let cols = weights.len();
    let n = (j.rows - index * j.pack * j.capacity).min(j.pack * j.capacity);
    // Reject non-canonical images before advancing the transcript.
    let images = &data[..cols * IMAGE_WORDS * 4];
    let word = |b: &[u8]| u32::from_le_bytes(b.try_into().unwrap());
    for (i, b) in images.chunks_exact(4).enumerate() {
        if word(b) >= spliff_core::b4::PRIMES[i / B4_N % 2] {
            return None;
        }
    }
    let mut panel_hash = blake3::Hasher::new_keyed(&j.seed);
    panel_hash
        .update(&(index as u64).to_le_bytes())
        .update(&(n as u64).to_le_bytes())
        .update(data);

    let mut reader = panel_hash.finalize_xof();

    for x in weights.iter_mut() {
        loop {
            let mut b = [0];
            reader.fill(&mut b);
            if b[0] != 255 {
                *x = b[0].wrapping_sub(127) as i8;
                break;
            }
        }
    }
    // Independently fold the public images and require the device's A*Z
    // to agree, even when the differential CPU witness test is disabled.
    let panels = j.rows.div_ceil(j.pack * j.capacity);
    let beta = j.params[j.params.len() - panels + index] as i32;
    let mut sums = vec![0i64; IMAGE_WORDS];
    for (col, &a) in images.chunks_exact(IMAGE_WORDS * 4).zip(weights.iter()) {
        let scale = i64::from(a) * i64::from(beta);
        for (s, b) in sums.iter_mut().zip(col.chunks_exact(4)) {
            *s += scale * i64::from(word(b));
        }
    }
    Some((*panel_hash.finalize().as_bytes(), sums))
}

fn push_panel(j: &mut TpuJob, (hash, sums): BoundPanel) {
    j.digest.push(hash);
    for (i, x) in sums.into_iter().enumerate() {
        let q = i / B4_N % 2;
        let slot = (i / (2 * B4_N) * B4_N + i % B4_N) * 2 + q;
        let value = i64::from(j.expected_image[slot]) + x;
        j.expected_image[slot] = value.rem_euclid(i64::from(spliff_core::b4::PRIMES[q])) as u32;
    }
    j.next += 1;
}

/// Bind a contiguous run of full panels in order. Hashes and image checks
/// are independent, only the final digest chain is sequential.
/// # Safety
/// Same buffer contract as spliff_tpu_absorb_v1. Capacity is in i8s.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_batch_v1(
    job: *mut TpuJob,
    data: *const u8,
    len: usize,
    alpha: *mut i8,
    capacity: usize,
) -> bool {
    let (Some(j), Some(buf)) = (job.as_mut(), bytes(data, len)) else {
        return false;
    };
    let k = j.capacity;
    let stride = 4 * k * (IMAGE_WORDS + k + PROJECTIONS);
    let count = len / stride;
    if alpha.is_null()
        || !len.is_multiple_of(stride)
        || count == 0
        || j.next + count > j.rows / (j.pack * k)
        || capacity < count * k
    {
        return false;
    }
    let out = slice::from_raw_parts_mut(alpha, count * k);
    let results: Option<Vec<_>> = buf
        .par_chunks_exact(stride)
        .zip(out.par_chunks_exact_mut(k))
        .enumerate()
        .map(|(i, (panel, weights))| bind_panel(j, j.next + i, panel, weights))
        .collect();
    let Some(results) = results else { return false };
    for value in results {
        push_panel(j, value);
    }
    true
}

impl TpuJob {
    fn folded(&self, words: &[u32]) -> Option<FoldedTableState> {
        let m = self.relation.tables[0].num_wires as usize * self.pack;
        if self.next != self.rows.div_ceil(self.pack * self.capacity)
            || words.len() != m + IMAGE_WORDS
            || words[m..] != self.expected_image
        {
            return None;
        }
        let folded_z: Vec<i32> = words[..m].iter().map(|&x| x as i32).collect();
        if folded_z
            .iter()
            .any(|v| v.unsigned_abs() as usize > 127 * self.rows.div_ceil(self.pack))
        {
            return None;
        }
        let mut folded_b4_cm = Vec::with_capacity(B4_RANK);
        for c in words[m..].chunks_exact(B4_N * 2) {
            let ring = B4Ring {
                p1: std::array::from_fn(|i| c[i * 2]),
                p2: std::array::from_fn(|i| c[i * 2 + 1]),
            };
            folded_b4_cm.push(ring);
        }
        let bits = self.rows as u64 * self.relation.tables[0].num_wires as u64;
        Some(FoldedTableState {
            table_idx: 0,
            active_rows: self.rows as u64,
            pack_rows: self.pack as u16,
            num_panels: self.next as u32,
            folded_z,
            folded_b4_cm,
            panel_commitments_digest: self.digest.finish(),
            link_eval_claims: vec![],
            telemetry: EngineTelemetry {
                device_name: "spliff-tpu-mxu",
                total_witness_bits: bits,
                ..Default::default()
            },
        })
    }
}

// The shared prover replays the compact public/hint stream for its direct
// matrix opening. It obtains Stage 1 from the TPU without recomputing it.
struct Ready(FoldedTableState);
impl FusedTableEngine for Ready {
    fn name(&self) -> &'static str {
        "spliff-tpu-mxu"
    }
    fn prove_table_fused(
        &self,
        _: u16,
        _: &TableSpec,
        _: &dyn TableInputStream,
        _: &[u8; 32],
        _: PrivacyMode,
    ) -> FoldedTableState {
        self.0.clone()
    }
}

/// Pass Z followed by [rank,frequency,prime] residues to the shared prover.
/// Return the receipt length or zero on failure. The compact inputs are
/// used to check the rows during the direct matrix opening.
/// # Safety
/// job must be live. state and planes must be readable for n and count
/// aligned u32 words. out must be null or independently writable for cap bytes.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_finish_v1(
    job: *const TpuJob,
    state: *const u32,
    n: usize,
    planes: *const u32,
    count: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    let Some(j) = job.as_ref() else { return 0 };
    if state.is_null() || n > MAX_WIDTH + IMAGE_WORDS {
        return 0;
    }
    let Some(st) = j.folded(slice::from_raw_parts(state, n)) else {
        return 0;
    };
    let Some(inputs) = j.planes(planes, count) else {
        return 0;
    };
    let Ok(wire) = try_prove_relation(&Ready(st), &j.relation, &j.stmt, &[&inputs], PRIVACY) else {
        return 0;
    };
    if !valid(&j.relation, &j.stmt, &wire) {
        return 0;
    }
    write(&wire, out, cap)
}

fn valid(b: &SrelBundle, stmt: &[u8], wire: &[u8]) -> bool {
    if wire.len() <= PROOF_MAGIC.len() + 64 || !wire.starts_with(PROOF_MAGIC) {
        return false;
    }
    VerifierKey::from_srel(b.clone()).verify(stmt, wire)
}

/// Release the opaque handle.
/// # Safety
/// Pass null or a live pointer returned by spliff_tpu_begin_v1, only once.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_free_v1(job: *mut TpuJob) {
    if !job.is_null() {
        drop(Box::from_raw(job));
    }
}

impl TpuJob {
    unsafe fn planes<'a>(&self, planes: *const u32, count: usize) -> Option<Planes<'a>> {
        let t = &self.relation.tables[0];
        if planes.is_null()
            || count != (t.public_ties + t.num_hints) as usize * self.rows.div_ceil(32)
        {
            return None;
        }
        Some(Planes {
            data: slice::from_raw_parts(planes, count),
            rows: self.rows,
            public: t.public_ties as usize,
        })
    }
}
struct Planes<'a> {
    data: &'a [u32],
    rows: usize,
    public: usize,
}
impl TableInputStream for Planes<'_> {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        let stride = self.rows.div_ceil(32);
        for (plane, source) in self.data.chunks_exact(stride).enumerate() {
            for i in 0..n {
                let t = start as usize + i;
                let bit = (source[t / 32] >> (t % 32)) & 1;
                if plane < self.public {
                    public[i * self.public.div_ceil(32) + plane / 32] |= bit << (plane % 32);
                } else {
                    hints[(plane - self.public) * n.div_ceil(32) + i / 32] |= bit << (i % 32);
                }
            }
        }
    }
}

/// Compare the complete state including the incremental digest to spliff-cpu.
/// # Safety
/// job must be live, state and planes readable for n and count aligned u32 words.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_matches_cpu_v1(
    job: *const TpuJob,
    state: *const u32,
    n: usize,
    planes: *const u32,
    count: usize,
) -> bool {
    let Some(j) = job.as_ref() else {
        return false;
    };
    let spec = &j.relation.tables[0];
    if state.is_null() || n > MAX_WIDTH + IMAGE_WORDS {
        return false;
    }
    let Some(got) = j.folded(slice::from_raw_parts(state, n)) else {
        return false;
    };
    let Some(inputs) = j.planes(planes, count) else {
        return false;
    };
    let engine = spliff_cpu::CpuEngine::new();
    let mut s = Session::new(spec, j.rows as u64, &j.seed, PRIVACY);
    s.capacity = j.capacity;
    s.count = j.next;
    let mut reduction = spliff_cpu::panel::Reduction::new(&s, 0, "reference");
    for first in (0..s.count).step_by(16) {
        let parts: Vec<_> = (first..s.count.min(first + 16))
            .into_par_iter()
            .map(|i| engine.execute_panel(&s, i, &inputs))
            .collect();
        for (p, values) in parts {
            reduction.push(&s, &p, values);
        }
    }
    let cpu = reduction.finish(&s, 0.0);
    got.folded_z == cpu.folded_z
        && got.folded_b4_cm == cpu.folded_b4_cm
        && got.panel_commitments_digest == cpu.panel_commitments_digest
}

/// Standalone shared-column transcript. All lengths here are bytes. Phase 0
/// returns the layout and B4 key. Phase 1 binds C and returns both factors
/// of J. Phase 2 binds Y and triangular G and returns signed challenge bytes.
/// Phase 3 is an optional differential check against the Rust backend.
/// A length query (null out) never advances the transcript.
///
/// # Safety
/// job must be live and exclusive. The two independent buffers must be
/// readable for len and writable for cap bytes respectively, or null at zero.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_global_v2(
    job: *mut TpuJob,
    phase: u32,
    input: *const u8,
    len: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    use spliff_verify::links::{
        bin1::{Bin1, R},
        fold::{alpha, bits, Layout, TAU},
    };
    let Some(j) = job.as_mut() else {
        return 0;
    };
    let Some(data) = bytes(input, len) else {
        return 0;
    };
    let Some(l) = Layout::new(&j.relation, vec![j.rows], &j.stmt) else {
        return 0;
    };
    // J2 has R * blocks signed inputs per row. Every original bit
    // contributes at most R to a response in the worst case.
    if l.m > i32::MAX as usize / R
        || matches!(
            j.relation.name.as_str(),
            "qwen4-35b-a3b/routed-private" | "qwen4-35b-a3b/routed-public"
        )
    {
        return 0;
    }
    let images = 4 * l.k * IMAGE_WORDS;
    let y_bytes = 4 * R * l.k;
    let Some(entry) = l.gram_entry_bytes(&j.relation) else { return 0 };
    let g_bytes = entry * l.k * (l.k + 1) / 2;
    let mut result = Vec::new();
    match phase {
        0 => {
            let rings = l.m.div_ceil(B4_N);
            let size = 12 + 4 * rings * IMAGE_WORDS;
            if out.is_null() || cap < size {
                return size;
            }
            result.extend((l.k as u32).to_le_bytes());
            result.extend((l.m as u32).to_le_bytes());
            result.extend((entry as u32).to_le_bytes());
            for r in spliff_core::b4::key(rings) {
                for (x, y) in r.p1.into_iter().zip(r.p2) {
                    result.extend(x.to_le_bytes());
                    result.extend(y.to_le_bytes());
                }
            }
        }
        1 if len == images => {
            if data.chunks_exact(4).enumerate().any(|(i, b)| {
                u32::from_le_bytes(b.try_into().unwrap()) >= spliff_core::b4::PRIMES[i / B4_N % 2]
            }) {
                return 0;
            }
            let mut tr = l.begin(&j.relation.vk_digest(), &j.stmt);
            tr.absorb_bytes(b"b4", data);
            let Some(bin) = Bin1::new(&mut tr, bits(l.m)) else {
                return 0;
            };
            let size = 8 + bin.inner.len() + bin.outer.len();
            if out.is_null() || cap < size {
                return size;
            }
            result.extend((bin.low as u32).to_le_bytes());
            result.extend((bin.blocks as u32).to_le_bytes());
            result.extend(bin.inner.into_iter().chain(bin.outer).map(|x| x as u8));
            j.global = Some(tr);
        }
        2 if len == y_bytes + g_bytes => {
            let size = l.k * TAU;
            if out.is_null() || cap < size {
                return size;
            }
            let Some(mut tr) = j.global.take() else {
                return 0;
            };
            let (y, g) = data.split_at(y_bytes);
            let values: Vec<_> = y
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            if l.check_y(&values).is_none() {
                return 0;
            }
            tr.absorb_bytes(b"y", y);
            tr.absorb_bytes(b"gram", g);
            result.extend(alpha(&mut tr, l.k).into_iter().flatten().map(|v| v as u8));
        }
        3 if len.is_multiple_of(4) => {
            let size = images + y_bytes + g_bytes + TAU * l.k + 2 * TAU * l.m;
            if out.is_null() || cap < size {
                return size;
            }
            if !input.cast::<u32>().is_aligned() {
                return 0;
            }
            let Some(stream) = j.planes(input.cast(), len / 4) else {
                return 0;
            };
            let Ok(reference) = spliff_prover::links::stage1(
                &spliff_cpu::CpuEngine::new(),
                &j.relation,
                &j.stmt,
                &[&stream],
                PRIVACY,
            ) else {
                return 0;
            };
            for x in reference.images {
                result.extend(x.to_le_bytes());
            }
            for y in reference.y {
                result.extend(y.to_le_bytes());
            }
            for g in reference.gram {
                result.extend_from_slice(&g.to_le_bytes()[..entry]);
            }
            result.extend(reference.alpha.into_iter().flatten().map(|x| x as u8));
            for z in reference.z.into_iter().flatten() {
                result.extend(z.to_le_bytes());
            }
        }
        _ => return 0,
    }
    write(&result, out, cap)
}

/// Grouping and public key for the standalone B4 transcript. Lengths
/// are in u32 words. The key uses [ring, rank, frequency, prime].
/// # Safety
/// The job must be live. A non-null output must have capacity for cap words.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_b4_key_v1(
    job: *const TpuJob,
    out: *mut u32,
    cap: usize,
) -> usize {
    let Some(j) = job.as_ref() else { return 0 };
    let Some((layout, shape)) = spliff_verify::b4_folded::layout(&j.relation, j.rows, &j.stmt)
    else {
        return 0;
    };
    let rings = shape.pack * shape.stride() / B4_N;
    let size = 3 + rings * IMAGE_WORDS;
    if out.is_null() || cap < size {
        return size;
    }
    let mut words = Vec::with_capacity(size);
    words.extend([layout.k as u32, shape.pack as u32, shape.groups as u32]);
    for poly in spliff_core::b4::key(rings) {
        for (x, y) in poly.p1.into_iter().zip(poly.p2) {
            words.extend([x, y]);
        }
    }
    write(&words, out, cap)
}

// Callbacks borrow Rust-owned challenge and output arrays for one round.
// Lengths for the three signed factors are per row, each has BIN1_R rows.
type Project = unsafe extern "C" fn(
    *const i8,
    usize,
    *const i8,
    usize,
    *const i8,
    usize,
    *mut i32,
    *mut u64,
) -> bool;
type Fold = unsafe extern "C" fn(*const i16, *mut i16) -> bool;

struct Rounds {
    project: Project,
    fold: Fold,
    k: usize,
    height: usize,
}
impl stage1::ColumnRounds for Rounds {
    fn project(&self, j: &stage1::TensorBin1) -> Result<(Vec<i32>, Vec<u64>), ProveError> {
        let mut y = vec![0; self.k * stage1::BIN1_R];
        let mut gram = vec![0; self.k * (self.k + 1) / 2];
        // SAFETY: callback contract from spliff_tpu_rounds_v2.
        let ok = unsafe {
            (self.project)(
                j.s1.as_ptr(),
                1 << j.l1,
                j.s2.as_ptr(),
                1 << j.l2,
                j.b3.as_ptr(),
                1 << j.l3,
                y.as_mut_ptr(),
                gram.as_mut_ptr(),
            )
        };
        ok.then_some((y, gram)).ok_or(ProveError::InvalidRow)
    }
    fn fold(&self, alpha: &[stage1::FoldRow]) -> Result<Vec<Vec<stage1::FoldRow>>, ProveError> {
        if alpha.len() != self.k {
            return Err(ProveError::Layout);
        }
        let mut z = vec![[0; spliff_verify::links::fold::TAU]; self.height];
        // SAFETY: callback contract from spliff_tpu_rounds_v2.
        let ok = unsafe { (self.fold)(alpha.as_ptr().cast(), z.as_mut_ptr().cast()) };
        ok.then_some(vec![z]).ok_or(ProveError::InvalidRow)
    }
}

struct DeviceColumns<'a> {
    rounds: Option<Rounds>,
    rows: usize,
    packed: &'a [u32],
    images: &'a [u32],
}

// B4 already has everything needed for the column tree on device.
// Only the PM60 path needs the packed rows for host image generation.
struct ResidentColumns<'a> {
    rounds: &'a Rounds,
    images: &'a [u32],
}
impl stage1::ResidentFold for ResidentColumns<'_> {
    fn b4_images(&mut self) -> Result<Vec<u32>, ProveError> {
        Ok(self.images.to_vec())
    }
    fn images(&mut self, _: &[Ring60]) -> Result<Vec<Vec<Ring60>>, ProveError> {
        Err(ProveError::Unsupported)
    }
    fn link_words(&mut self, _: usize, _: &[u32]) -> Result<Vec<u64>, ProveError> {
        Err(ProveError::Unsupported)
    }
    fn project(&mut self, j: &stage1::TensorBin1) -> Result<(Vec<i32>, Vec<u64>), ProveError> {
        stage1::ColumnRounds::project(self.rounds, j)
    }
    fn fold(&mut self, a: &[stage1::FoldRow]) -> Result<Vec<Vec<stage1::FoldRow>>, ProveError> {
        stage1::ColumnRounds::fold(self.rounds, a)
    }
}

impl TableInputStream for DeviceColumns<'_> {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }
    fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {
        unreachable!("device supplies the rendered trace")
    }
}

impl FusedTableEngine for DeviceColumns<'_> {
    fn name(&self) -> &'static str {
        "spliff-tpu-b4"
    }
    fn trace_table(
        &self,
        _: &TableSpec,
        _: &dyn TableInputStream,
        _: PrivacyMode,
        sink: &mut stage1::TraceSink<'_>,
    ) -> Result<(), ProveError> {
        sink(self.rows, 1, self.packed)
    }
    fn resident_b4_fold<'a>(
        &'a self,
        _: &'a SrelBundle,
        _: &'a stage1::FoldedLayout,
        _: &[&dyn TableInputStream],
        _: &[u8],
        _: PrivacyMode,
    ) -> Result<Box<dyn stage1::ResidentFold + 'a>, ProveError> {
        let rounds = self.rounds.as_ref().ok_or(ProveError::Unsupported)?;
        Ok(Box::new(ResidentColumns {
            rounds,
            images: self.images,
        }))
    }
    fn column_rounds(&self) -> Option<&dyn stage1::ColumnRounds> {
        self.rounds.as_ref().map(|v| v as &dyn stage1::ColumnRounds)
    }
    fn packed_b4(
        &self,
        _: &stage1::FoldedLayout,
        _: &[u64],
        _: PrivacyMode,
    ) -> Result<Vec<u32>, ProveError> {
        Ok(self.images.to_vec())
    }
    fn prove_table_fused(
        &self,
        _: u16,
        _: &TableSpec,
        _: &dyn TableInputStream,
        _: &[u8; 32],
        _: PrivacyMode,
    ) -> FoldedTableState {
        unreachable!("B4 standalone does not replay a panel fold")
    }
}

/// Consume packed 256-bit-aligned rows and [group, column, rank, prime,
/// frequency] images. Rust owns all challenge sampling and quotient checks.
/// # Safety
/// The job must be live. Inputs must be readable for their respective
/// lengths in u32 words. Output must be separately writable for cap bytes.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_b4_finish_v1(
    job: *const TpuJob,
    packed: *const u32,
    n: usize,
    images: *const u32,
    m: usize,
    out: *mut u8,
    cap: usize,
) -> usize {
    let Some(j) = job.as_ref() else { return 0 };
    let Some((layout, shape)) = spliff_verify::b4_folded::layout(&j.relation, j.rows, &j.stmt)
    else {
        return 0;
    };
    if packed.is_null()
        || images.is_null()
        || !packed.is_aligned()
        || !images.is_aligned()
        || n != j.rows * (shape.stride() / 32)
        || m != shape.groups * layout.k * IMAGE_WORDS
        || out.is_null()
    {
        return 0;
    }
    let device = DeviceColumns {
        rounds: None,
        rows: j.rows,
        packed: slice::from_raw_parts(packed, n),
        images: slice::from_raw_parts(images, m),
    };
    let vk = VerifierKey::from_srel(j.relation.clone());
    let Ok(receipt) = prove_b4_standalone_with_engine(
        &device,
        &vk,
        &j.stmt,
        &[&device],
        PRIVACY,
        TerminalProfile::default(),
    ) else {
        return 0;
    };
    write(&receipt, out, cap)
}

/// Prove using the device trace, optional B4 images and two synchronous
/// device callbacks. A wide table uses the regular folded PM60 opening.
/// # Safety
/// As for spliff_tpu_b4_finish_v1. Pass no packed rows for B4 and no
/// images for the PM60 opening. Callbacks must remain live for the
/// entire call and must not unwind or keep pointers. Project reads three
/// BIN1_R-row matrices and fills K*BIN1_R i32s and K*(K+1)/2 u64s. Fold reads
/// K*TAU i16s and fills ceil(rows/K)*width*TAU i16s.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_rounds_v2(
    job: *const TpuJob,
    k: usize,
    packed: *const u32,
    n: usize,
    images: *const u32,
    m: usize,
    project: Project,
    fold: Fold,
    out: *mut u8,
    cap: usize,
) -> usize {
    let Some(j) = job.as_ref() else { return 0 };
    let width = j.relation.tables[0].num_wires as usize;
    let b4 = spliff_verify::b4_folded::layout(&j.relation, j.rows, &j.stmt);
    let image_len = if let Some((l, shape)) = &b4 {
        if l.k != k {
            return 0;
        }
        shape.groups * k * IMAGE_WORDS
    } else {
        let Some(l) = spliff_verify::links::fold::Layout::for_folded(
            &j.relation,
            vec![j.rows],
            &j.stmt,
            false,
        ) else {
            return 0;
        };
        if l.k != k {
            return 0;
        }
        0
    };
    let packed_len = if b4.is_some() {
        0
    } else {
        j.rows * width.div_ceil(256) * 8
    };
    if n != packed_len
        || (n > 0 && (packed.is_null() || !packed.is_aligned()))
        || m != image_len
        || (m > 0 && (images.is_null() || !images.is_aligned()))
        || out.is_null()
    {
        return 0;
    }
    let device = DeviceColumns {
        rows: j.rows,
        packed: if n == 0 {
            &[]
        } else {
            slice::from_raw_parts(packed, n)
        },
        images: if m == 0 {
            &[]
        } else {
            slice::from_raw_parts(images, m)
        },
        rounds: Some(Rounds {
            project,
            fold,
            k,
            height: j.rows.div_ceil(k) * width,
        }),
    };
    let vk = VerifierKey::from_srel(j.relation.clone());
    let result = if b4.is_some() {
        prove_b4_standalone_with_engine(
            &device,
            &vk,
            &j.stmt,
            &[&device],
            PRIVACY,
            TerminalProfile::default(),
        )
    } else {
        folded::prove_folded_standalone_with_engine(
            Some(&device),
            &vk,
            &j.stmt,
            &[&device],
            PRIVACY,
            TerminalProfile::default(),
        )
    };
    match result {
        Ok(receipt) => write(&receipt, out, cap),
        Err(_) => 0,
    }
}
