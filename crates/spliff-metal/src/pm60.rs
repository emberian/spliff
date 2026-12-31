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
const _: () = assert!(PCS_BLOCK == 2048 && S1_BLOCK == 512);

fn words(data: &[u64]) -> &[u32] {
    // SAFETY: used only for initialized integer arrays, without padding.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data) / 4) }
}

pub(super) struct Plan {
    key: Buffer,
    tw: Buffer,
    spectra: Buffer,
    partial: Buffer,
    result: Buffer,
    rings: usize,
    pitch: usize,
    limit: usize,
}

impl Plan {
    fn new(d: &Job<'_>, key: &[Spectrum], pitch: usize, rings: usize, count: usize) -> Proof<Self> {
        if key.len() != S1_RANK * pitch || rings == 0 || rings > pitch || count == 0 {
            return Err(ProveError::Layout);
        }
        // Each ring expands to a 1 KiB spectrum. Bound the shared workspace
        // to 128 MiB of spectra regardless of the total proof size.
        let limit = count.min(64 * PCS_BLOCK / rings);
        let parts = rings.div_ceil(128);
        let roots = [0, 4, 2, 6, 1, 5, 3, 7].map(|e| pow60(ZETA16, e));
        Ok(Self {
            key: d.upload(words(key.as_flattened())),
            tw: d.upload(words(&roots)),
            spectra: d.buffer(limit * rings * 256),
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
        layout: [usize; 5],
    ) -> Proof<&[Image]> {
        if count > self.limit || count == 0 {
            return Err(ProveError::Layout);
        }
        let pool = Pool::new();
        let parts = self.rings.div_ceil(128);
        let [first, k, wr, pack, np] = layout;
        let required = if k == 0 {
            count * self.rings * 32
        } else {
            np * k * wr * 2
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
        ]);
        let mut cmd = d.commands(&pool);
        // SAFETY: callers provide either exactly count*rings signed rows
        // or a checked window into W. The encoder orders all three passes.
        unsafe {
            cmd.dispatch(
                Kernel::pm60_forward,
                &[&dims, data, &self.tw, &self.spectra],
                [self.rings, count, 1],
            );
            cmd.dispatch(
                Kernel::pm60_dot,
                &[&dims, &self.spectra, &self.key, &self.partial],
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
    let pool = Pool::new();
    let blocks = digits.len() / PCS_BLOCK;
    if let Some(key) = key {
        *plan = Some(Plan::new(d, key, PCS_BLOCK, PCS_BLOCK, blocks)?);
    }
    let src = digits.as_flattened();
    let ptr = src.as_ptr().cast::<u32>();
    // SAFETY: Metal only reads this slice and compute waits for completion.
    let shared = unsafe { d.shared(ptr.cast_mut(), src.len() / 2) };
    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
        eprintln!(
            "metal pm60_input blocks={blocks} shared={}",
            shared.is_some()
        );
    }
    let data = shared.unwrap_or_else(|| {
        // An arbitrary i16 slice need not be aligned for a u32 borrow.
        let mut data = d.buffer(src.len() / 2);
        let dst = data.cleared(src.len() / 2);
        // SAFETY: the writable allocation is disjoint and has exactly src.len() shorts.
        unsafe {
            dst.as_mut_ptr()
                .cast::<i16>()
                .copy_from_nonoverlapping(src.as_ptr(), src.len());
        }
        data
    });
    let images = plan
        .as_mut()
        .ok_or(ProveError::Layout)?
        .compute(d, &data, blocks, [0; 5])?
        .to_vec();
    drop(pool);
    Ok(images)
}

pub(super) fn columns(
    d: &Job<'_>,
    fl: &FoldedLayout,
    w: &Buffer,
    key: &[Ring60],
) -> Proof<Vec<Vec<Ring60>>> {
    let _pool = Pool::new();
    let (wr, np, pack) = (fl.w_rings[0], fl.p_cnt[0], fl.c_pack[0]);
    let cols = fl.c_panels(0) * fl.k;
    let rings = wr * pack;
    let spectra: Vec<_> = key
        .par_iter()
        .map(|r| {
            let mut r = *r;
            transform_ring60(&mut r, false);
            ntt16::forward(&r)
        })
        .collect();
    let mut plan = Plan::new(d, &spectra, S1_BLOCK, rings, cols)?;
    let mut out = vec![[0; 64]; cols * S1_RANK];
    for first in (0..cols).step_by(plan.limit) {
        let n = plan.limit.min(cols - first);
        let images = plan.compute(d, w, n, [first, fl.k, wr, pack, np])?;
        out.par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(|(rank, rows)| {
                for (dst, image) in rows[first..first + n].iter_mut().zip(images) {
                    *dst = PcsKey::finish_frequency_dot(image[rank]);
                }
            });
    }
    Ok(vec![out])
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
    let (n, wr) = (513, 200);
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
    assert_eq!((pack, cols), (2, 384));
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
    let got = columns(&d, &fl, &w, &coeff).unwrap();
    assert_eq!(got[0].len(), cols * S1_RANK);
    for col in [0, 127, 128, 255, 256, 327, 328, 383] {
        let values: Vec<_> = (0..wr * pack)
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
            assert_eq!(got[0][rank * cols + col], want);
        }
    }
}
