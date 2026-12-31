//! Shared forward transform and rank products for PM60 columns and PCS blocks.
use crate::runtime::{Buffer, Job, Kernel, Pool};
use rayon::prelude::*;
use spliff_core::{
    field::{ntt16, pow60, transform_ring60, ZETA16},
    Ring60,
};
use spliff_prover::{
    stage1::{FoldedLayout, S1_BLOCK, S1_RANK},
    ProveError,
};
use spliff_verify::pcs::{PcsKey, PCS_BLOCK};

type Spectrum = [u64; 128];
type Image = [Spectrum; S1_RANK];
type Proof<T> = Result<T, ProveError>;
enum Input<'a> {
    Packed(usize, &'a Buffer),
    Columns([usize; 6]),
    Signed16(usize),
    Signed8(usize),
    Signed32(usize),
}
const _: () = assert!(PCS_BLOCK == 2048 && S1_BLOCK == 512);

fn words(data: &[u64]) -> &[u32] {
    // SAFETY: used only for initialized integer arrays, without padding.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data) / 4) }
}

pub(super) struct Plan {
    key: Buffer,
    tw: Buffer,
    spectra: Buffer,
    nonzero: Buffer,
    partial: Buffer,
    result: Buffer,
    rings: usize,
    pitch: usize,
    limit: usize,
}

impl Plan {
    fn new(d: &Job<'_>, key: &[Spectrum], pitch: usize, rings: usize, count: usize) -> Proof<Self> {
        if key.len() != S1_RANK * pitch {
            return Err(ProveError::Layout);
        }
        Self::from_buffer(d, d.upload(words(key.as_flattened())), pitch, rings, count)
    }

    fn from_buffer(
        d: &Job<'_>,
        key: Buffer,
        pitch: usize,
        rings: usize,
        count: usize,
    ) -> Proof<Self> {
        if key.len() != S1_RANK * pitch * 256 || rings == 0 || rings > pitch || count == 0 {
            return Err(ProveError::Layout);
        }
        // Each ring expands to a 1 KiB spectrum. Bound the shared workspace
        // to 128 MiB of spectra regardless of the total proof size.
        let limit = count.min(64 * PCS_BLOCK / rings);
        let parts = rings.div_ceil(128);
        let roots = [0, 4, 2, 6, 1, 5, 3, 7].map(|e| pow60(ZETA16, e));
        Ok(Self {
            key,
            tw: d.upload(words(&roots)),
            spectra: d.buffer(limit * rings * 256),
            nonzero: d.buffer((limit * rings).div_ceil(4)),
            partial: d.buffer(limit * S1_RANK * parts * 256),
            result: d.buffer(limit * S1_RANK * 256),
            rings,
            pitch,
            limit,
        })
    }
    fn compute(
        &mut self,
        d: &Job<'_>,
        data: &Buffer,
        count: usize,
        input: Input<'_>,
    ) -> Proof<&[Image]> {
        if count > self.limit || count == 0 {
            return Err(ProveError::Layout);
        }
        let pool = Pool::new();
        let parts = self.rings.div_ceil(128);
        let mut ids = data;
        let ([first, k, wr, pack, np, offset], required, bytes) = match input {
            Input::Columns(layout) => {
                let [_, k, wr, _, np, _] = layout;
                (layout, np * k * wr * 2, 0)
            }
            Input::Packed(first, blocks) => {
                if first + count > blocks.len() {
                    return Err(ProveError::Layout);
                }
                ids = blocks;
                ([first, 0, 0, 0, 0, 0], (first + count) * self.rings * 4, 0)
            }
            Input::Signed16(first) => {
                ([first, 0, 0, 0, 0, 0], (first + count) * self.rings * 32, 2)
            }
            Input::Signed8(first) => ([first, 0, 0, 0, 0, 0], (first + count) * self.rings * 16, 1),
            Input::Signed32(first) => {
                ([first, 0, 0, 0, 0, 0], (first + count) * self.rings * 64, 4)
            }
        };
        if data.len() < required {
            return Err(ProveError::Layout);
        }
        let dims = d.upload(&[
            self.rings as u32,
            self.pitch as u32,
            parts as u32,
            first as u32,
            k as u32,
            wr as u32,
            pack as u32,
            np as u32,
            d.skip_zeros as u32,
            count as u32,
            bytes,
            offset as u32,
        ]);
        let mut cmd = d.commands(&pool);
        // SAFETY: callers provide signed rows, a checked window into W,
        // or checked indices into a full-block-padded packed buffer.
        // Only packed mode consumes ids. The encoder orders all passes.
        unsafe {
            cmd.dispatch(
                Kernel::pm60_forward,
                &[&dims, data, &self.tw, &self.spectra, &self.nonzero, ids],
                [self.rings, count, 1],
            );
            cmd.dispatch(
                Kernel::pm60_dot,
                &[
                    &dims,
                    &self.spectra,
                    &self.key,
                    &self.partial,
                    &self.nonzero,
                ],
                [S1_RANK, count.div_ceil(4), parts],
            );
            cmd.dispatch(
                Kernel::pm60_reduce,
                &[&dims, &self.partial, &self.result],
                [count * S1_RANK, 1, 1],
            );
            let ms = cmd.commit().wait();
            if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
                let source = if k == 0 { "tree" } else { "columns" };
                eprintln!(
                    "metal pm60_{source} count={count} rings={} gpu_ms={ms:.6}",
                    self.rings
                );
            }
            let raw = self.result.read(count * S1_RANK * 256);
            assert!(raw.as_ptr().cast::<Image>().is_aligned());
            Ok(std::slice::from_raw_parts(raw.as_ptr().cast(), count))
        }
    }
}

pub(super) fn tree(
    d: &Job<'_>,
    plan: &mut Option<Plan>,
    key: Option<&[Spectrum]>,
    digits: &[[i16; 64]],
) -> Proof<Vec<Image>> {
    if digits.is_empty() || digits.len() % PCS_BLOCK != 0 || digits.len() > 64 * PCS_BLOCK {
        return Err(ProveError::Layout);
    }
    let _pool = Pool::new();
    // SAFETY: each signed ring has no padding. The synchronous dispatch
    // releases the read-only mapping before the caller reuses its stripe.
    let blocks = digits.len() / PCS_BLOCK;
    let shared = unsafe { d.shared(digits.as_ptr().cast_mut().cast(), digits.len() * 32) };
    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
        eprintln!(
            "metal pm60_input blocks={blocks} shared={}",
            shared.is_some()
        );
    }
    let data = match shared {
        Some(data) => data,
        None => {
            let mut data = d
                .try_buffer(digits.len() * 32)
                .ok_or(ProveError::Unsupported)?;
            data.write_rings(0, digits);
            data
        }
    };
    tree_buffer(d, plan, key, &data, 0, blocks)
}

/// A retained stripe is already in its final source allocation.
pub(super) fn tree_buffer(
    d: &Job<'_>,
    plan: &mut Option<Plan>,
    key: Option<&[Spectrum]>,
    data: &Buffer,
    first: usize,
    blocks: usize,
) -> Proof<Vec<Image>> {
    let _pool = Pool::new();
    if let Some(key) = key {
        *plan = Some(Plan::new(d, key, PCS_BLOCK, PCS_BLOCK, blocks)?);
    }
    Ok(plan
        .as_mut()
        .ok_or(ProveError::Layout)?
        .compute(d, data, blocks, Input::Signed16(first))?
        .to_vec())
}

/// Read the prover's radix-four bytes in key order. A single plan holds
/// the prepared key and bounded scratch for the entire first level.
pub(super) fn radix4(d: &Job<'_>, key: &[Spectrum], digits: &[i8]) -> Proof<Vec<Image>> {
    const BLOCK_BYTES: usize = PCS_BLOCK * 64;
    if digits.is_empty() || digits.len() % 64 != 0 {
        return Err(ProveError::Layout);
    }
    let _pool = Pool::new();
    let total = digits.len().div_ceil(BLOCK_BYTES);
    let mut plan = Plan::new(d, key, PCS_BLOCK, PCS_BLOCK, total)?;
    let mut images = Vec::with_capacity(total);
    for batch in digits.chunks(plan.limit * BLOCK_BYTES) {
        let blocks = batch.len().div_ceil(BLOCK_BYTES);
        let words = blocks * BLOCK_BYTES / 4;
        // SAFETY: borrow only complete blocks. The synchronous dispatch
        // reads bytes and releases its commands before the borrow ends.
        let shared = if batch.len() == words * 4 {
            unsafe { d.shared(batch.as_ptr().cast_mut().cast(), words) }
        } else {
            None
        };
        if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
            eprintln!(
                "metal pm60_input blocks={blocks} shared={} radix4=true",
                shared.is_some()
            );
        }
        let data = shared.unwrap_or_else(|| {
            let mut buf = d.buffer(words);
            let dst = buf.cleared(words);
            // SAFETY: batch fits the zero-extended buffer and has byte alignment.
            unsafe {
                dst.as_mut_ptr()
                    .cast::<i8>()
                    .copy_from_nonoverlapping(batch.as_ptr(), batch.len());
            }
            buf
        });
        images.extend_from_slice(plan.compute(d, &data, blocks, Input::Signed8(0))?);
    }
    Ok(images)
}

/// Each unique block refers to its original row in padded 16-bit codes.
/// Keep the full key pitch even for a shorter logical block.
pub(super) fn resident(
    d: &Job<'_>,
    key: &[Spectrum],
    data: &Buffer,
    width: usize,
    ids: &Buffer,
) -> Proof<Vec<Image>> {
    // SAFETY: the immutable representative list was initialized by upload.
    let blocks = unsafe { ids.read(ids.len()) };
    if !matches!(width, 1024 | 2048 | 4096 | 8192)
        || blocks.is_empty()
        || blocks
            .iter()
            .any(|&i| i as usize >= data.len() / (width * 4))
    {
        return Err(ProveError::Layout);
    }
    products(d, key, data, width, blocks.len(), |first| {
        Input::Packed(first, ids)
    })
}

/// The prover emits the next level in signed coefficient order. Read
/// that layout directly, without packing an intermediate i16 stripe.
pub(super) fn upper(d: &Job<'_>, key: &[Spectrum], rings: &[[i32; 64]]) -> Proof<Vec<Image>> {
    if rings.is_empty()
        || !rings.len().is_multiple_of(PCS_BLOCK)
        || rings.len() > u32::MAX as usize / 64
        || key.len() != S1_RANK * PCS_BLOCK
    {
        return Err(ProveError::Unsupported);
    }
    let _pool = Pool::new();
    let len = rings.len() * 64;
    let ptr = rings.as_ptr().cast::<u32>();
    // SAFETY: the input is contiguous initialized i32s. All commands
    // finish and release their read-only views before this call returns.
    let data = unsafe { d.shared(ptr.cast_mut(), len) }
        .unwrap_or_else(|| d.upload(unsafe { std::slice::from_raw_parts(ptr, len) }));
    products(
        d,
        key,
        &data,
        PCS_BLOCK,
        rings.len() / PCS_BLOCK,
        Input::Signed32,
    )
}

fn products<'a>(
    d: &Job<'_>,
    key: &[Spectrum],
    data: &Buffer,
    width: usize,
    count: usize,
    input: impl Fn(usize) -> Input<'a>,
) -> Proof<Vec<Image>> {
    let pitch = key.len() / S1_RANK;
    if !matches!(pitch, 2048 | 4096 | 8192) || pitch < width || key.len() != pitch * S1_RANK {
        return Err(ProveError::Unsupported);
    }
    let _pool = Pool::new();
    let src = words(key.as_flattened());
    // SAFETY: the plan stays local and every batch completes before
    // returning the prover's read-only frequency key.
    let shared = unsafe { d.shared(src.as_ptr().cast_mut(), src.len()) };
    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
        eprintln!("metal pm60_key pitch={pitch} shared={}", shared.is_some());
    }
    let buffer = shared.unwrap_or_else(|| d.upload(src));
    let mut plan = Plan::from_buffer(d, buffer, pitch, width, count)?;
    let mut images = Vec::with_capacity(count);
    for first in (0..count).step_by(plan.limit) {
        let n = plan.limit.min(count - first);
        images.extend_from_slice(plan.compute(d, data, n, input(first))?);
    }
    Ok(images)
}

pub(super) fn columns(
    d: &Job<'_>,
    fl: &FoldedLayout,
    tables: &[Buffer],
    key: &[Ring60],
) -> Proof<Vec<Vec<Ring60>>> {
    let _pool = Pool::new();
    let spectra: Vec<_> = key
        .par_iter()
        .map(|r| {
            let mut r = *r;
            transform_ring60(&mut r, false);
            ntt16::forward(&r)
        })
        .collect();
    let mut result = Vec::with_capacity(tables.len());
    for (t, w) in tables.iter().enumerate() {
        let (wr, np, pack) = (fl.w_rings[t], fl.p_cnt[t], fl.c_pack[t]);
        let cols = fl.c_panels(t) * fl.k;
        // A wide row uses successive blocks of the same 512-ring key.
        // Keep the host's [block, rank, column] ordering.
        let mut out = vec![[0; 64]; fl.sb_cnt[t] * cols * S1_RANK];
        // Allocate once per table. Only the final block can be shorter,
        // so the key pitch and all workspace capacities remain sufficient.
        let mut plan = Plan::new(d, &spectra, S1_BLOCK, S1_BLOCK.min(wr * pack), cols)?;
        for (block, dst) in out.chunks_exact_mut(cols * S1_RANK).enumerate() {
            let offset = block * S1_BLOCK;
            plan.rings = S1_BLOCK.min(wr * pack - offset);
            for first in (0..cols).step_by(plan.limit) {
                let n = plan.limit.min(cols - first);
                let input = Input::Columns([first, fl.k, wr, pack, np, offset]);
                let images = plan.compute(d, w, n, input)?;
                dst.par_chunks_exact_mut(cols)
                    .enumerate()
                    .for_each(|(rank, rows)| {
                        for (v, image) in rows[first..first + n].iter_mut().zip(images) {
                            *v = PcsKey::finish_frequency_dot(image[rank]);
                        }
                    });
            }
        }
        result.push(out);
    }
    Ok(result)
}

#[test]
fn pm60_dot_zero_skip_preserves_stale_spectra() {
    use spliff_core::PrivacyMode;
    let engine = crate::MetalAmxEngine::try_new().unwrap();
    let _pool = Pool::new();
    // Cross both the 128-ring split and the four-block dot boundary.
    let (rings, count) = (129, 5);
    let key = vec![[1; 128]; rings * S1_RANK];
    for mode in [
        PrivacyMode::ZkStructuralZeroSkip,
        PrivacyMode::ZkConstantTime,
    ] {
        let d = engine.device.job(mode);
        let mut plan = Plan::new(&d, &key, rings, rings, count).unwrap();
        let mut data = d.buffer(count * rings * 64);
        // First leave a nonzero spectrum and flag at every index.
        for row in data.cleared(data.len()).chunks_exact_mut(64) {
            row[0] = 1;
        }
        plan.compute(&d, &data, count, Input::Signed32(0)).unwrap();
        let rows = data.cleared(data.len());
        rows[(rings + 127) * 64 + 31] = 1;
        rows[(4 * rings + 128) * 64 + 63] = 1;
        let got = plan.compute(&d, &data, count, Input::Signed32(0)).unwrap();
        for (image, word) in got.iter().zip([0, 1 << 31, 0, 0, 1 << 63]) {
            assert_eq!(*image, [ntt16::forward_binary(word); S1_RANK]);
        }
        // SAFETY: both passes completed. Only structural mode leaves the
        // previous spectrum in place for the first (now empty) ring.
        let first = unsafe { plan.spectra.read(256) };
        assert_eq!(first, words(&[u64::from(d.skip_zeros); 128]));
    }
}

#[test]
fn radix4_bytes_match_padded_signed_blocks() {
    use spliff_core::PrivacyMode;
    use spliff_prover::FusedTableEngine;

    let engine = crate::MetalAmxEngine::try_new().unwrap();
    let key = PcsKey::universal().prepared_freqs();
    let mut digits = vec![0i8; (64 * PCS_BLOCK + 3) * 64];
    let mut padded = vec![[0i16; 64]; PCS_BLOCK];
    for (i, x) in digits[..192].iter_mut().enumerate() {
        *x = (i % 4) as i8 - 2;
        padded[i / 64][i % 64] = i16::from(*x);
    }
    digits.copy_within(..192, 64 * PCS_BLOCK * 64);
    let job = engine.device.job(PrivacyMode::default());
    let expected = tree(&job, &mut None, Some(key), &padded).unwrap();
    for mode in [
        PrivacyMode::ZkConstantTime,
        PrivacyMode::ZkStructuralZeroSkip,
    ] {
        let blocks = engine.radix4_blocks(key, &digits, mode).unwrap();
        assert_eq!(blocks.len(), 65);
        assert_eq!(blocks[0], expected[0]);
        assert_eq!(blocks[64], expected[0]);
        assert!(blocks[1..64].iter().flatten().flatten().all(|&x| x == 0));
        assert!(engine.radix4_blocks(key, &digits[..63], mode).is_err());
    }
}

#[test]
fn signed_blocks_match_cpu() {
    use spliff_core::field::{signed60, P60};
    let engine = crate::MetalAmxEngine::try_new().unwrap();
    let key = PcsKey::universal();
    let d = engine.device.job(spliff_core::PrivacyMode::default());
    let mut plan = None;
    for n in [5, 1] {
        let digits: Vec<[i16; 64]> = (0..n * PCS_BLOCK)
            .map(|i| {
                std::array::from_fn(|j| {
                    if i % 7 == 0 {
                        0
                    } else {
                        (i * 38777 + j * 4031) as i16
                    }
                })
            })
            .collect();
        let result = tree(
            &d,
            &mut plan,
            (n == 5).then(|| key.prepared_freqs()),
            &digits,
        )
        .unwrap();
        let wide: Vec<_> = digits.iter().map(|r| r.map(i32::from)).collect();
        assert!(upper(&d, key.prepared_freqs(), &wide).unwrap() == result);
        for (src, got) in digits.chunks_exact(PCS_BLOCK).zip(result) {
            let a: Vec<_> = src
                .iter()
                .map(|v| {
                    let mut r = v.map(|x| signed60(x.into()));
                    transform_ring60(&mut r, false);
                    r
                })
                .collect();
            assert!(got.as_flattened().iter().all(|&x| x < P60));
            let want = key.commit_block_coeff(&a);
            for (i, s) in got.into_iter().enumerate() {
                assert_eq!(PcsKey::finish_frequency_dot(s), want[i]);
            }
        }
    }
}

#[test]
fn packed_columns_match_cpu_across_stripes() {
    use spliff_core::{PrivacyMode, SrelBundle, TableSpec};
    use spliff_verify::links::fold::Layout;

    // Five 128-column panels, two per key. The third pack includes zero
    // padding and the last stripe starts in the middle of that pack.
    for (n, wr) in [(513, 200), (65, 1025)] {
        let s = SrelBundle {
            name: "packed".into(),
            tables: vec![TableSpec {
                name: "bits".into(),
                num_wires: (wr * 64) as u32,
                public_ties: 0,
                num_hints: 0,
                onehot_chunks: vec![],
                constraints: vec![],
                forward_schedule: vec![],
            }],
            hotwire: None,
            shout_roms: vec![],
            twist_memories: vec![],
        };
        let l = Layout::new(&s, vec![n], &[]).unwrap();
        let fl = FoldedLayout::new(&s, &l).unwrap();
        let pack = fl.c_pack[0];
        let cols = fl.c_panels(0) * fl.k;
        if wr == 200 {
            assert_eq!((pack, cols), (2, 384));
        } else {
            assert_eq!(fl.sb_cnt[0], 3);
        }
        let packed: Vec<u64> = (0..fl.p_cnt[0] * fl.k * wr)
            .map(|i| {
                if i < n * wr {
                    (i as u64).wrapping_mul(0x91855f66fdcb4493)
                } else {
                    0
                }
            })
            .collect();
        let engine = crate::MetalAmxEngine::try_new().unwrap();
        let d = engine.device.job(PrivacyMode::ZkConstantTime);
        let w = d.upload(words(&packed));
        let key = PcsKey::universal();
        let coeff: Vec<_> = key
            .inner
            .chunks_exact(PCS_BLOCK)
            .flat_map(|r| r[..S1_BLOCK].iter().copied())
            .map(|mut x| {
                transform_ring60(&mut x, true);
                x
            })
            .collect();
        let got = columns(&d, &fl, &[w], &coeff).unwrap();
        assert_eq!(got[0].len(), cols * S1_RANK * fl.sb_cnt[0]);
        for (block, dst) in got[0].chunks_exact(cols * S1_RANK).enumerate() {
            let start = block * S1_BLOCK;
            for col in [0, 63, 64, 65, 127, 128, 255, 256, 327, 328, 383]
                .into_iter()
                .filter(|&c| c < cols)
            {
                let values: Vec<_> = (start..(start + S1_BLOCK).min(wr * pack))
                    .map(|j| {
                        let p = col / fl.k * pack + j / wr;
                        let at = (p * fl.k + col % fl.k) * wr + j % wr;
                        ntt16::forward_binary(packed.get(at).copied().unwrap_or(0))
                    })
                    .collect();
                for rank in 0..S1_RANK {
                    let keys = &key.prepared_freqs()[rank * PCS_BLOCK..][..values.len()];
                    let mut want = ntt16::dot(std::iter::once((keys, values.as_slice())));
                    transform_ring60(&mut want, true);
                    assert_eq!(dst[rank * cols + col], want);
                }
            }
        }
    }
}
