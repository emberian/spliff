//! Caller buffers are borrowed for the duration of each call. Jobs are opaque
//! handles. Callback buffers are borrowed only during that callback.
use super::*;
use rayon::prelude::*;
use std::{mem::MaybeUninit, ptr, slice};
use zeroize::Zeroize;

unsafe fn input_slice<'a, T>(p: *const T, n: usize) -> Option<&'a [T]> {
    if n == 0 {
        return Some(&[]);
    }
    if p.is_null() || !p.is_aligned() || n > isize::MAX as usize / size_of::<T>() {
        return None;
    }
    Some(slice::from_raw_parts(p, n))
}

unsafe fn bundle(p: *const u8, n: usize) -> Option<SrelBundle> {
    let b = SrelBundle::decode(input_slice(p, n)?)?;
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
        if !out.is_aligned() {
            return 0;
        }
        ptr::copy_nonoverlapping(data.as_ptr(), out, data.len());
    }
    data.len()
}

/// Return required u32 count, or zero on invalid or unsupported input. An
/// undersized output is left untouched. The five header words give wires,
/// hint count, public count, op count and cone descriptor count, followed
/// by the trace schedule and the common signed cone program.
///
/// # Safety
/// Input must be readable for len bytes. If non-null, out must be aligned
/// and independently writable for cap u32 words.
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
    let (Ok(ops), Ok(rows)) = (u32::try_from(code.len() / 10), u32::try_from(cone.rows.len()))
    else {
        return 0;
    };
    let header = [
        t.num_wires,
        t.num_hints,
        t.public_ties,
        ops,
        rows,
    ];
    let parts = [header.as_slice(), &code, cone.rows.as_flattened(), &cone.terms];
    let Some(size) = parts.iter().try_fold(0usize, |n, part| n.checked_add(part.len())) else {
        return 0;
    };
    if size > isize::MAX as usize / size_of::<u32>() {
        return 0;
    }
    if out.is_null() || cap < size {
        return size;
    }
    if !out.is_aligned() {
        return 0;
    }
    let mut offset = 0;
    for part in parts {
        ptr::copy_nonoverlapping(part.as_ptr(), out.add(offset), part.len());
        offset += part.len();
    }
    size
}

/// Verify a standalone receipt. Replay-bound receipts need a separate binding.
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
    let (Some(bytes), Some(stmt), Some(proof)) = (
        input_slice(srel, len),
        input_slice(statement, stmt_len),
        input_slice(receipt, size),
    ) else {
        return false;
    };
    let Some(profile) = SpliffProof::profile_from_bytes(proof) else {
        return false;
    };
    // Validate the schedule in place and hash the canonical bytes directly.
    let Some((b, digest)) = SrelBundle::decode_single_table_for_verify(bytes) else {
        return false;
    };
    b.hotwire.is_none()
        && VerifierKey::from_srel_with_digest(b, digest).verify_hiding(stmt, proof, profile)
}

use spliff_core::field::B4_RANK;
use spliff_cpu::panel::{Session, MAX_WIDTH, PROJECTIONS};
const IMAGE_WORDS: usize = spliff_core::b4::IMAGE;
const PRIVACY: PrivacyMode = PrivacyMode::ZkStructuralZeroSkip;
// The three-axis callback and two-factor explicit transcript are distinct ABIs.
const _: () = assert!(stage1::BIN1_R == 768);
const _: () = assert!(spliff_verify::links::bin1::R == 256);

/// Opaque handle. Holds public metadata and an incremental transcript only.
pub struct TpuJob {
    vk: VerifierKey,
    stmt: Vec<u8>,
    rows: usize,
    pack: usize,
    capacity: usize,
    seed: [u8; 32],
    next: usize,
    digest: spliff_cpu::composite::PanelChain,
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
    let (Some(relation), Some(stmt)) = (bundle(srel, len), input_slice(statement, stmt_len)) else {
        return ptr::null_mut();
    };
    let t = &relation.tables[0];
    let Some(public_bits) = rows.checked_mul(t.public_ties as usize) else {
        return ptr::null_mut();
    };
    let width = t.num_wires as usize;
    let Some((pack, capacity)) = spliff_core::b4::layout(width) else {
        return ptr::null_mut();
    };
    if rows == 0
        || rows.div_ceil(pack) > i32::MAX as usize / 127
        || relation::check_app_statement(&relation, &[rows], public_bits, stmt).is_none()
        || t.onehot_chunks.iter().any(|c| {
            1u32.checked_shl(c.log_width.into())
                .and_then(|len| c.base_wire.checked_add(len))
                .is_none_or(|end| end > t.num_wires)
        })
        || spliff_vulkan::schedule(t).is_err()
        || t.constraints.iter().any(|r| !r.wires_in_range(t.num_wires))
        || !spliff_cpu::cone::Cone::new(t)
            .is_ok_and(|cone| cone.rows.len() <= i32::MAX as usize / pack)
    {
        return ptr::null_mut();
    }
    let vk = VerifierKey::from_srel(relation);
    let seed = replay_seed(&vk.vk_digest, blake3::hash(stmt).as_bytes(), 0);
    Box::into_raw(Box::new(TpuJob {
        vk,
        stmt: stmt.to_vec(),
        rows,
        pack,
        capacity,
        seed,
        next: 0,
        digest: spliff_cpu::composite::PanelChain::new(seed),
        expected_image: vec![0; IMAGE_WORDS],
        global: None,
    }))
}

/// Increase panel capacity for device comparisons before absorption.
/// Replay receipts require the canonical panel boundaries. Standalone
/// proofs use their own verifier-selected column layout.
/// # Safety
/// Job must be live and exclusive.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_capacity_v1(job: *mut TpuJob, k: usize) -> bool {
    let Some(j) = job.as_mut() else { return false };
    if j.next != 0 || !matches!(k, 256 | 1024) || k < j.capacity {
        return false;
    }
    j.capacity = k;
    true
}

// Caller reserves rings * IMAGE_WORDS words. The byte ABI accepts
// unaligned output and specifies little-endian words.
unsafe fn write_key<const BYTE_ABI: bool>(mut out: *mut u32, rings: usize) {
    for poly in spliff_core::b4::key_tiles(rings, 128).flatten() {
        for (x, y) in poly.p1.into_iter().zip(poly.p2) {
            if BYTE_ABI {
                out.write_unaligned(x.to_le());
                out.add(1).write_unaligned(y.to_le());
            } else {
                out.write(x);
                out.add(1).write(y);
            }
            out = out.add(2);
        }
    }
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
    let Some(j) = job.as_ref() else { return 0 };
    let width = j.vk.srel.tables[0].num_wires as usize;
    let rings = (j.pack * width).div_ceil(B4_N);
    let stride = rings * (B4_N / 32);
    let count = j.rows.div_ceil(j.pack * j.capacity);
    let header = [
        j.pack as u32,
        j.capacity as u32,
        stride as u32,
        PROJECTIONS as u32,
        count as u32,
    ];
    let masks = header.len() + rings * IMAGE_WORDS;
    let weights = masks + 2 * PROJECTIONS * stride;
    let size = weights + count;
    if out.is_null() || cap < size {
        return size;
    }
    if !out.is_aligned() {
        return 0;
    }
    write(&header, out, cap);
    write_key::<false>(out.add(header.len()), rings);
    let planes = spliff_cpu::panel::replay_masks(&j.seed, stride);
    write(&planes, out.add(masks), weights - masks);
    for i in 0..count {
        out.add(weights + i).write(spliff_cpu::panel::panel_beta(&j.seed, i) as u32);
    }
    size
}

/// Absorb column images [column,rank,prime,frequency], Gram, then Bin1, all
/// contiguous little-endian u32. These values depend on the witness.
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
    let (Some(j), Some(data)) = (job.as_mut(), input_slice(panel, len)) else {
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
    let mut weights = [0; 1024];
    let mut sums = vec![0; IMAGE_WORDS];
    let Some(hash) = bind_panel(j, index, data, &mut weights[..cols], &mut sums) else {
        return false;
    };
    push_panels(j, &[hash], &sums);
    write(&weights[..cols], alpha, capacity);
    true
}

fn canonical_images(images: &[u8]) -> bool {
    images.chunks_exact(B4_N * 4).enumerate().all(|(i, plane)| {
        let prime = spliff_core::b4::PRIMES[i % 2];
        plane.as_chunks::<4>().0.iter().all(|&b| u32::from_le_bytes(b) < prime)
    })
}

fn bind_panel(
    j: &TpuJob,
    index: usize,
    data: &[u8],
    weights: &mut [i8],
    sums: &mut [i64],
) -> Option<[u8; 32]> {
    let cols = weights.len();
    let n = (j.rows - index * j.pack * j.capacity).min(j.pack * j.capacity);
    // Reject non-canonical images before advancing the transcript.
    let images = &data[..cols * IMAGE_WORDS * 4];
    if !canonical_images(images) {
        return None;
    }
    let mut panel_hash = blake3::Hasher::new_keyed(&j.seed);
    panel_hash
        .update(&(index as u64).to_le_bytes())
        .update(&(n as u64).to_le_bytes())
        .update(data);

    spliff_cpu::panel::sample_alpha(&panel_hash, weights);
    // Fold the public images for comparison with the device's final image.
    let beta = spliff_cpu::panel::panel_beta(&j.seed, index);
    for (col, &a) in images.chunks_exact(IMAGE_WORDS * 4).zip(weights.iter()) {
        let scale = i64::from(a) * i64::from(beta);
        for (s, &b) in sums.iter_mut().zip(col.as_chunks::<4>().0) {
            *s += scale * i64::from(u32::from_le_bytes(b));
        }
    }
    Some(panel_hash.finalize().into())
}

fn push_panels(j: &mut TpuJob, hashes: &[[u8; 32]], sums: &[i64]) {
    for &hash in hashes {
        j.digest.push(hash);
    }
    for (i, &x) in sums.iter().enumerate() {
        let q = i / B4_N % 2;
        let slot = (i / (2 * B4_N) * B4_N + i % B4_N) * 2 + q;
        let value = i64::from(j.expected_image[slot]) + x;
        j.expected_image[slot] = value.rem_euclid(i64::from(spliff_core::b4::PRIMES[q])) as u32;
    }
    j.next += hashes.len();
}

/// Bind a contiguous run of full panels in order. Hashes and image checks
/// are parallel. Only the digest needs to be accumulated in panel order.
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
    let (Some(j), Some(buf)) = (job.as_mut(), input_slice(data, len)) else {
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
    // Keep caller storage untouched until every panel has been validated.
    let mut out = vec![0; count * k];
    let mut hashes = vec![[0; 32]; count];
    // The job bounds 127 * total_columns by i32::MAX. Even the sum of
    // absolute contributions of 31-bit residues therefore fits in i64.
    // Accumulate locally and reduce modulo each prime once per batch.
    let sums = buf
        .par_chunks_exact(stride)
        .zip(out.par_chunks_exact_mut(k))
        .zip(hashes.par_iter_mut())
        .enumerate()
        .try_fold(
            || vec![0i64; IMAGE_WORDS],
            |mut sums, (i, ((panel, weights), hash))| {
                *hash = bind_panel(j, j.next + i, panel, weights, &mut sums)?;
                Some(sums)
            },
        )
        .try_reduce_with(|mut left, right| {
            for (a, b) in left.iter_mut().zip(right) {
                *a += b;
            }
            Some(left)
        });
    let Some(Some(sums)) = sums else { return false };
    push_panels(j, &hashes, &sums);
    write(&out, alpha, capacity);
    true
}

impl TpuJob {
    fn folded(&self, words: &[u32]) -> Option<FoldedTableState> {
        let m = self.vk.srel.tables[0].num_wires as usize * self.pack;
        if self.next != self.rows.div_ceil(self.pack * self.capacity)
            || words.len() != m + IMAGE_WORDS
            || words[m..] != self.expected_image
        {
            return None;
        }
        let limit = 127 * self.rows.div_ceil(self.pack);
        if words[..m].iter().any(|&v| (v as i32).unsigned_abs() as usize > limit) {
            return None;
        }
        let folded_z = words[..m].iter().map(|&x| x as i32).collect();
        let mut folded_b4_cm = Vec::with_capacity(B4_RANK);
        for c in words[m..].chunks_exact(B4_N * 2) {
            let ring = B4Ring {
                p1: std::array::from_fn(|i| c[i * 2]),
                p2: std::array::from_fn(|i| c[i * 2 + 1]),
            };
            folded_b4_cm.push(ring);
        }
        let bits = self.rows as u64 * self.vk.srel.tables[0].num_wires as u64;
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

/// Pass Z followed by [rank,frequency,prime] residues to build a replay-bound
/// receipt directly from the device's folded state, verified against the
/// independent CPU replay binding of the compact inputs. The caller must
/// supply trusted inputs. Replay checks the contraction of those inputs.
/// Return the receipt length or zero on failure.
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
    if state.is_null() || !state.is_aligned() || n > MAX_WIDTH + IMAGE_WORDS {
        return 0;
    }
    let Some(inputs) = j.planes(planes, count) else {
        return 0;
    };
    if !inputs.matches_public(&j.stmt) {
        return 0;
    }
    let Some(mut st) = j.folded(slice::from_raw_parts(state, n)) else {
        return 0;
    };
    let wire = cascade::prove_folded(&j.vk, &j.stmt, std::slice::from_ref(&st));
    st.folded_z.zeroize();
    let Ok(wire) = wire else { return 0 };
    let Ok(binding) = replay_relation(
        &spliff_cpu::CpuEngine::new(),
        &j.vk,
        &j.stmt,
        &[&inputs],
        PRIVACY,
    ) else {
        return 0;
    };
    if !j.vk.verify_folded(&j.stmt, &wire, &binding) {
        return 0;
    }
    write(&wire, out, cap)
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
        let t = &self.vk.srel.tables[0];
        let width = (t.public_ties as usize).checked_add(t.num_hints as usize)?;
        if count != width.checked_mul(self.rows.div_ceil(32))? {
            return None;
        }
        Some(Planes {
            data: input_slice(planes, count)?,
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

impl Planes<'_> {
    // Replay binds the statement digest and the panel digest separately.
    // Check the public prefix against the actual input lanes before proving.
    fn matches_public(&self, statement: &[u8]) -> bool {
        if self.public == 0 {
            return true;
        }
        let Some(bits) = self.rows.checked_mul(self.public) else { return false };
        if bits.div_ceil(8) > statement.len() {
            return false;
        }
        let stride = self.rows.div_ceil(32);
        for (field, src) in self.data[..self.public * stride].chunks(32 * stride).enumerate() {
            let width = src.len() / stride;
            for block in 0..stride {
                let mut tile = [0; 32];
                for (x, plane) in tile.iter_mut().zip(src.chunks_exact(stride)) {
                    *x = plane[block];
                }
                spliff_core::srel::transpose32(&mut tile);
                let live = (self.rows - block * 32).min(32);
                for (lane, &word) in tile[..live].iter().enumerate() {
                    let bit = (block * 32 + lane) * self.public + field * 32;
                    if width == 32 && bit.is_multiple_of(8) {
                        if statement[bit / 8..bit / 8 + 4] != word.to_le_bytes() {
                            return false;
                        }
                    } else {
                        for i in 0..width {
                            let expected = statement[(bit + i) / 8] >> ((bit + i) % 8) & 1;
                            if (word >> i) & 1 != u32::from(expected) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

impl TableInputStream for Planes<'_> {
    fn total_rows(&self) -> u64 {
        self.rows as u64
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(start <= self.total_rows() && n as u64 <= self.total_rows() - start);
        if n == 0 {
            return;
        }
        let stride = self.rows.div_ceil(32);
        let first = start as usize / 32;
        let shift = start as usize % 32;
        let pitch = n.div_ceil(32);
        let mask = u32::MAX >> ((32 - n % 32) % 32);
        let (ties, advice) = self.data.split_at(self.public * stride);
        let load = |plane: &[u32], i: usize| {
            let lo = plane[first + i] >> shift;
            if shift == 0 {
                lo
            } else {
                lo | (plane.get(first + i + 1).copied().unwrap_or(0) << (32 - shift))
            }
        };
        // Hints already have the requested bit order. Avoid unpacking and
        // repacking every bit, even for batches starting between words.
        for (src, dst) in advice.chunks_exact(stride).zip(hints.chunks_exact_mut(pitch)) {
            if shift == 0 {
                dst.copy_from_slice(&src[first..first + pitch]);
            } else {
                for (i, word) in dst.iter_mut().enumerate() {
                    *word = load(src, i);
                }
            }
            dst[pitch - 1] &= mask;
        }
        if self.public == 0 {
            return;
        }
        let words = self.public.div_ceil(32);
        for (block, rows) in public[..n * words].chunks_mut(32 * words).enumerate() {
            for (field, planes) in ties.chunks(32 * stride).enumerate() {
                let mut tile = [0; 32];
                for (x, src) in tile.iter_mut().zip(planes.chunks_exact(stride)) {
                    *x = load(src, block);
                }
                spliff_core::srel::transpose32(&mut tile);
                for (row, word) in rows.chunks_exact_mut(words).zip(tile) {
                    row[field] = word;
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
    let spec = &j.vk.srel.tables[0];
    if state.is_null() || !state.is_aligned() || n > MAX_WIDTH + IMAGE_WORDS {
        return false;
    }
    let Some(inputs) = j.planes(planes, count) else {
        return false;
    };
    if !inputs.matches_public(&j.stmt) {
        return false;
    }
    let Some(mut got) = j.folded(slice::from_raw_parts(state, n)) else {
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
    let mut cpu = reduction.finish(&s, 0.0);
    let same_len = got.folded_z.len() == cpu.folded_z.len();
    let mismatch = got.folded_z.iter().zip(&cpu.folded_z)
        .fold(0, |diff, (a, b)| diff | (a ^ b));
    got.folded_z.zeroize();
    cpu.folded_z.zeroize();
    same_len && mismatch == 0 && got.folded_b4_cm == cpu.folded_b4_cm
        && got.panel_commitments_digest == cpu.panel_commitments_digest
}

// The byte ABI permits unaligned, initially uninitialized output. Encode each
// word directly into its slot so even a large Z needs no serialization buffer.
fn encode_words<T: Copy, const N: usize>(
    dst: &mut [MaybeUninit<u8>],
    words: &[T],
    encode: impl Fn(T) -> [u8; N],
) {
    debug_assert_eq!(dst.len(), N * words.len());
    for (slot, &word) in dst.as_chunks_mut::<N>().0.iter_mut().zip(words) {
        *slot = encode(word).map(MaybeUninit::new);
    }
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
    let Some(data) = input_slice(input, len) else {
        return 0;
    };
    let Some(l) = Layout::new(&j.vk.srel, vec![j.rows], &j.stmt) else {
        return 0;
    };
    // J2 has R * blocks signed inputs per row. Every original bit
    // contributes at most R to a response in the worst case.
    if l.m > i32::MAX as usize / R
        || matches!(
            j.vk.srel.name.as_str(),
            "qwen4-35b-a3b/routed-private"
                | "qwen4-35b-a3b/routed-public"
                | "qwen4-35b-a3b/unbound-replay-private"
                | "qwen4-35b-a3b/unbound-replay-public"
        )
    {
        return 0;
    }
    let images = 4 * l.k * IMAGE_WORDS;
    let y_bytes = 4 * R * l.k;
    let Some(entry) = l.gram_entry_bytes(&j.vk.srel) else { return 0 };
    let g_bytes = entry * l.k * (l.k + 1) / 2;
    match phase {
        0 if len == 0 => {
            let rings = l.m.div_ceil(B4_N);
            let size = 12 + 4 * rings * IMAGE_WORDS;
            if out.is_null() || cap < size {
                return size;
            }
            let header = [l.k as u32, l.m as u32, entry as u32].map(u32::to_le_bytes);
            write(header.as_flattened(), out, cap);
            write_key::<true>(out.add(12).cast(), rings);
            size
        }
        1 if len == images => {
            if !canonical_images(data) {
                return 0;
            }
            let Some((inner, outer)) = Bin1::factor_lengths(bits(l.m)) else {
                return 0;
            };
            let size = 8 + inner + outer;
            if out.is_null() || cap < size {
                return size;
            }
            let mut tr = l.begin(&j.vk.vk_digest, &j.stmt);
            tr.absorb_bytes(b"b4", data);
            let Some(bin) = Bin1::new(&mut tr, bits(l.m)) else {
                return 0;
            };
            let header = [bin.low as u32, bin.blocks as u32].map(u32::to_le_bytes);
            write(header.as_flattened(), out, cap);
            write(&bin.inner, out.add(8).cast(), inner);
            write(&bin.outer, out.add(8 + inner).cast(), outer);
            j.global = Some(tr);
            size
        }
        2 if len == y_bytes + g_bytes => {
            let size = l.k * TAU;
            if out.is_null() || cap < size {
                return size;
            }
            let (y, g) = data.split_at(y_bytes);
            let values: Vec<_> = y.as_chunks::<4>().0.iter().copied()
                .map(i32::from_le_bytes).collect();
            if l.check_y(&values).is_none() {
                return 0;
            }
            let Some(mut tr) = j.global.take() else {
                return 0;
            };
            tr.absorb_bytes(b"y", y);
            tr.absorb_bytes(b"gram", g);
            let coins = alpha(&mut tr, l.k);
            let dst = slice::from_raw_parts_mut(out.cast(), size);
            encode_words(dst, coins.as_flattened(), |v| [v as u8]);
            size
        }
        3 if len.is_multiple_of(4) => {
            let size = images + y_bytes + g_bytes + TAU * l.k + 2 * TAU * l.m;
            if out.is_null() || cap < size {
                return size;
            }
            let Some(stream) = j.planes(input.cast(), len / 4) else {
                return 0;
            };
            let Ok(mut reference) = spliff_prover::links::stage1(
                &spliff_cpu::CpuEngine::new(),
                &j.vk.srel,
                &j.stmt,
                &[&stream],
                PRIVACY,
            ) else {
                return 0;
            };
            if reference.images.len() != images / 4
                || reference.y.len() != y_bytes / 4
                || reference.gram.len() != g_bytes / entry
                || reference.alpha.len() != l.k
                || reference.z.len() != l.m
            {
                reference.z.zeroize();
                return 0;
            }
            let dst = slice::from_raw_parts_mut(out.cast(), size);
            let (c, rest) = dst.split_at_mut(images);
            let (y, rest) = rest.split_at_mut(y_bytes);
            let (g, rest) = rest.split_at_mut(g_bytes);
            let (a, z) = rest.split_at_mut(TAU * l.k);
            encode_words(c, &reference.images, u32::to_le_bytes);
            encode_words(y, &reference.y, i32::to_le_bytes);
            if entry == 4 {
                encode_words(g, &reference.gram, |x| (x as u32).to_le_bytes());
            } else {
                encode_words(g, &reference.gram, u64::to_le_bytes);
            }
            encode_words(a, reference.alpha.as_flattened(), |v| [v as u8]);
            encode_words(z, reference.z.as_flattened(), i16::to_le_bytes);
            reference.z.zeroize();
            size
        }
        _ => 0,
    }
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
    let Some((layout, shape)) = spliff_verify::b4_folded::layout(&j.vk.srel, j.rows, &j.stmt)
    else {
        return 0;
    };
    let rings = shape.pack * shape.stride() / B4_N;
    let size = 3 + rings * IMAGE_WORDS;
    if out.is_null() || cap < size {
        return size;
    }
    if !out.is_aligned() {
        return 0;
    }
    let header = [layout.k as u32, shape.pack as u32, shape.groups as u32];
    write(&header, out, cap);
    write_key::<false>(out.add(header.len()), rings);
    size
}

// Callbacks borrow Rust-owned challenge and output arrays for one round.
// Pass the shared row count first, followed by each factor and its row width.
type Project = unsafe extern "C" fn(
    usize,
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
        // SAFETY: callback contract from spliff_tpu_rounds_v3.
        let ok = unsafe {
            (self.project)(
                stage1::BIN1_R,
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
        if !ok {
            y.zeroize();
            gram.zeroize();
            return Err(ProveError::InvalidRow);
        }
        Ok((y, gram))
    }
    fn fold(&self, alpha: &[stage1::FoldRow]) -> Result<Vec<Vec<stage1::FoldRow>>, ProveError> {
        if alpha.len() != self.k {
            return Err(ProveError::Layout);
        }
        let mut z = vec![[0; spliff_verify::links::fold::TAU]; self.height];
        // SAFETY: callback contract from spliff_tpu_rounds_v3.
        let ok = unsafe { (self.fold)(alpha.as_ptr().cast(), z.as_mut_ptr().cast()) };
        if !ok {
            z.zeroize();
            return Err(ProveError::InvalidRow);
        }
        Ok(vec![z])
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

impl TpuJob {
    unsafe fn finish_columns(
        &self,
        device: DeviceColumns<'_>,
        b4: bool,
        out: *mut u8,
        cap: usize,
    ) -> usize {
        let profile = TerminalProfile::default();
        let result = if b4 {
            prove_b4_standalone_with_engine(
                &device, &self.vk, &self.stmt, &[&device], PRIVACY, profile,
            )
        } else {
            folded::prove_folded_standalone_with_engine(
                Some(&device), &self.vk, &self.stmt, &[&device], PRIVACY, profile,
            )
        };
        let Ok(receipt) = result else { return 0 };
        if !self.vk.verify_hiding(&self.stmt, &receipt, profile) {
            return 0;
        }
        write(&receipt, out, cap)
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
    let Some((layout, shape)) = spliff_verify::b4_folded::layout(&j.vk.srel, j.rows, &j.stmt)
    else {
        return 0;
    };
    if j.rows.checked_mul(shape.stride() / 32) != Some(n)
        || m != shape.groups * layout.k * shape.image_words()
        || out.is_null()
    {
        return 0;
    }
    let (Some(packed), Some(images)) = (input_slice(packed, n), input_slice(images, m)) else {
        return 0;
    };
    let device = DeviceColumns { rounds: None, rows: j.rows, packed, images };
    j.finish_columns(device, true, out, cap)
}

/// Prove using the device trace, optional B4 images and two synchronous
/// device callbacks. A wide table uses the regular folded PM60 opening.
/// # Safety
/// As for spliff_tpu_b4_finish_v1. Pass no packed rows for B4 and no
/// images for the PM60 opening. Callbacks must remain live for the
/// entire call and must not unwind or keep pointers. Project receives R = 768,
/// reads three R-row matrices and fills K*R i32s and K*(K+1)/2 u64s. Fold reads
/// K*TAU i16s and fills ceil(rows/K)*width*TAU i16s.
#[no_mangle]
pub unsafe extern "C" fn spliff_tpu_rounds_v3(
    job: *const TpuJob,
    k: usize,
    packed: *const u32,
    n: usize,
    images: *const u32,
    m: usize,
    project: Option<Project>,
    fold: Option<Fold>,
    out: *mut u8,
    cap: usize,
) -> usize {
    let (Some(j), Some(project), Some(fold)) = (job.as_ref(), project, fold) else {
        return 0;
    };
    let width = j.vk.srel.tables[0].num_wires as usize;
    let b4 = spliff_verify::b4_folded::layout(&j.vk.srel, j.rows, &j.stmt);
    let (columns, height, packed_len, image_len) = if let Some((l, shape)) = &b4 {
        (l.k, l.m, 0, shape.groups * l.k * shape.image_words())
    } else {
        let Some(l) = spliff_verify::links::fold::Layout::for_folded(
            &j.vk.srel,
            vec![j.rows],
            &j.stmt,
            false,
        ) else {
            return 0;
        };
        let Some(words) = j.rows.checked_mul(width.div_ceil(256) * 8) else {
            return 0;
        };
        (l.k, l.m, words, 0)
    };
    if k != columns
        || n != packed_len
        || m != image_len
        || height > isize::MAX as usize / size_of::<stage1::FoldRow>()
        || out.is_null()
    {
        return 0;
    }
    let (Some(packed), Some(images)) = (input_slice(packed, n), input_slice(images, m)) else {
        return 0;
    };
    let device = DeviceColumns {
        rows: j.rows,
        packed,
        images,
        rounds: Some(Rounds {
            project,
            fold,
            k,
            height,
        }),
    };
    j.finish_columns(device, b4.is_some(), out, cap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_panels_preserve_order_and_reject_atomically() {
        const K: usize = 32;
        const STRIDE: usize = 4 * K * (IMAGE_WORDS + K + PROJECTIONS);
        let srel = spliff_apps::contract("spl", 1).unwrap().srel;
        let seed = [9; 32];
        let job = || TpuJob {
            vk: VerifierKey::from_srel(srel.clone()),
            stmt: vec![],
            rows: 3 * K,
            pack: 1,
            capacity: K,
            seed,
            next: 0,
            digest: spliff_cpu::composite::PanelChain::new(seed),
            expected_image: vec![0; IMAGE_WORDS],
            global: None,
        };
        let mut batch = job();
        let mut single = job();
        let mut data = vec![0u8; 3 * STRIDE];
        for (i, word) in data.chunks_exact_mut(4).enumerate() {
            let value = (i as u32).wrapping_mul(0x9e37_79b9) & 0x3fff_ffff;
            word.copy_from_slice(&value.to_le_bytes());
        }
        let mut alpha = [i8::MIN; 3 * K];
        let mut reference = [0; 3 * K];
        // SAFETY: disjoint live jobs, exact panel lengths and separate output buffers.
        unsafe {
            data[2 * STRIDE..][..4].copy_from_slice(&spliff_core::b4::PRIMES[0].to_le_bytes());
            assert!(!spliff_tpu_batch_v1(
                &mut batch, data.as_ptr(), data.len(), alpha.as_mut_ptr(), alpha.len(),
            ));
            assert_eq!(alpha, [i8::MIN; 3 * K]);
            assert_eq!(batch.next, 0);
            assert_eq!(batch.digest.finish(), single.digest.finish());
            assert_eq!(batch.expected_image, single.expected_image);
            data[2 * STRIDE..][..4].fill(0);
            assert!(spliff_tpu_batch_v1(
                &mut batch, data.as_ptr(), data.len(), alpha.as_mut_ptr(), alpha.len(),
            ));
            for (i, panel) in data.chunks_exact(STRIDE).enumerate() {
                assert!(spliff_tpu_absorb_v1(
                    &mut single, i, panel.as_ptr(), panel.len(), reference[i * K..].as_mut_ptr(), K,
                ));
            }
        }
        assert_eq!(alpha, reference);
        assert_eq!(batch.next, single.next);
        assert_eq!(batch.digest.finish(), single.digest.finish());
        assert_eq!(batch.expected_image, single.expected_image);
    }

    #[test]
    fn key_serialization_matches_native_and_unaligned_byte_layouts() {
        let expected: Vec<_> = spliff_core::b4::key(2)
            .into_iter()
            .flat_map(|r| r.p1.into_iter().zip(r.p2).flat_map(|(a, b)| [a, b]))
            .collect();
        let mut words = vec![0; 2 * IMAGE_WORDS];
        let mut bytes = vec![0xffu8; 2 + 4 * words.len()];
        // SAFETY: both buffers have room for the two complete images.
        unsafe {
            write_key::<false>(words.as_mut_ptr(), 2);
            write_key::<true>(bytes.as_mut_ptr().add(1).cast(), 2);
        }
        assert_eq!(words, expected);
        assert_eq!(bytes[0], 0xff);
        assert_eq!(bytes.last(), Some(&0xff));
        for (b, x) in bytes[1..].chunks_exact(4).zip(expected) {
            assert_eq!(b, x.to_le_bytes());
        }
    }

    #[test]
    fn plane_windows_match_scalar_bits_and_repack_without_padding() {
        let rows = 103usize;
        let stride = rows.div_ceil(32);
        for (ties, advice) in [(0usize, 9usize), (1, 0), (33, 37), (64, 3)] {
            let data: Vec<_> = (0..(ties + advice) * stride)
                .map(|i| (i as u32 + 1).wrapping_mul(0x9e37_79b9))
                .collect();
            let stream = Planes { data: &data, rows, public: ties };
            let mut statement = vec![0u8; (rows * ties).div_ceil(8)];
            for i in 0..rows * ties {
                let r = i / ties;
                let bit = data[i % ties * stride + r / 32] >> (r % 32) & 1;
                statement[i / 8] |= (bit as u8) << (i % 8);
            }
            assert!(stream.matches_public(&statement));
            if ties != 0 {
                statement[0] ^= 1;
                assert!(!stream.matches_public(&statement));
            }
            let spec = TableSpec {
                name: "planes".into(),
                num_wires: ties as u32 + 2,
                public_ties: ties as u32,
                num_hints: advice as u32,
                constraints: vec![],
                onehot_chunks: vec![],
                forward_schedule: vec![],
            };
            for (start, n) in [(0, 103usize), (32, 32), (3, 63), (31, 65), (64, 39), (102, 1)] {
                let mut expected = vec![0; (ties + advice) * n.div_ceil(32)];
                for plane in 0..ties + advice {
                    for r in 0..n {
                        let i = start + r;
                        let bit = data[plane * stride + i / 32] >> (i % 32) & 1;
                        expected[plane * n.div_ceil(32) + r / 32] |= bit << (r % 32);
                    }
                }
                let packed = spliff_cpu::panel::inputs(&spec, &stream, start as u64, n);
                assert_eq!(packed, expected, "{ties} ties, rows {start} + {n}");
            }
        }
    }
}
