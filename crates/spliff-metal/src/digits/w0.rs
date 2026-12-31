//! A tree reader reuses its host page after every batch. Keep the signed
//! shorts in proof-owned shared storage, used first by the tree and then
//! by either the B4 code expansion or the PM60 coefficient contraction.
use super::*;
use spliff_prover::stage1::{FoldedLayout, W0Contraction, W0Projection, W0Source};
use spliff_verify::pcs::PCS_BLOCK;

const C: usize = 0;
const Z: usize = 1;
const YG: usize = 2;

struct Source {
    data: Buffer,
    len: usize,
    written: usize,
}

impl Source {
    fn complete(&self) -> bool {
        self.written == self.data.len() / 32
    }
}

#[derive(Default)]
pub(crate) struct Cache {
    sources: [Option<Source>; 3],
    active: Option<usize>,
}

impl Cache {
    pub fn select(&mut self, job: &Job<'_>, fl: &FoldedLayout, source: W0Source) {
        match source {
            W0Source::C => self.begin(job, C, fl.c_total),
            W0Source::Z => self.begin(job, Z, fl.z_total),
        }
    }

    pub fn select_yg(&mut self, job: &Job<'_>, fl: &FoldedLayout) {
        self.begin(job, YG, fl.ygz_total);
    }

    fn begin(&mut self, job: &Job<'_>, index: usize, len: usize) {
        self.active = None;
        // Re-selecting a source must never reuse a previous tree's digits.
        self.sources[index] = None;
        if !job.skip_zeros || !(1..=MAX_LOGICAL_RINGS).contains(&len) {
            return;
        }
        let _pool = Pool::new();
        if let Some(data) = job.try_buffer(len.next_multiple_of(PCS_BLOCK) * 32) {
            self.sources[index] = Some(Source {
                data,
                len,
                written: 0,
            });
            self.active = Some(index);
        }
    }

    pub fn stripe(&mut self, first: bool, digits: &[[i16; 64]]) -> Proof<Option<(&Buffer, usize)>> {
        let Some(i) = self.active else {
            return Ok(None);
        };
        let src = self.sources[i].as_mut().unwrap();
        if first != (src.written == 0)
            || digits.is_empty()
            || digits.len() > 64 * PCS_BLOCK
            || !digits.len().is_multiple_of(PCS_BLOCK)
            || digits.len() > src.data.len() / 32 - src.written
        {
            return Err(ProveError::Layout);
        }
        let block = src.written / PCS_BLOCK;
        src.data.write_rings(src.written, digits);
        src.written += digits.len();
        if src.complete() {
            self.active = None;
        }
        Ok(Some((&src.data, block)))
    }

    pub fn detach(self, job: Job<'_>) -> Option<Box<dyn W0Contraction + '_>> {
        self.sources.iter().any(Option::is_some).then(|| {
            Box::new(Pending {
                job,
                sources: self.sources,
            }) as Box<dyn W0Contraction>
        })
    }
}

struct Pending<'a> {
    job: Job<'a>,
    sources: [Option<Source>; 3],
}

impl W0Contraction for Pending<'_> {
    fn encode<'a>(
        self: Box<Self>,
        source: DigitSource<'_>,
        width: usize,
        fl: &FoldedLayout,
    ) -> Proof<Box<dyn DigitsHandle + 'a>>
    where
        Self: 'a,
    {
        let Pending { job, sources } = *self;
        if !source.narrow || source.rings < fl.w0_total {
            return Err(ProveError::Unsupported);
        }
        let pool = Pool::new();
        let mut codes = allocate(&job, source, width)?;
        let mut live = vec![false; source.rings];
        let mut spans = Vec::new();
        for (i, levels, len) in [
            (C, &fl.w0_c_levels, fl.c_total),
            (Z, &fl.w0_z_levels, fl.z_total),
            (YG, &fl.w0_ygz_levels, fl.ygz_total),
        ] {
            let retained = sources[i].as_ref().filter(|s| s.complete() && s.len == len);
            if levels.is_empty()
                || (i != YG && retained.is_none())
                || (retained.is_some() && levels[0].1 != len)
            {
                return Err(ProveError::Unsupported);
            }
            for (level, &(seg, n, _, _)) in levels.iter().enumerate() {
                if n != seg.len {
                    return Err(ProveError::Unsupported);
                }
                spans.push((seg.offset, n, retained.filter(|_| level == 0)));
            }
        }
        for seg in [fl.w0_c_ulo, fl.w0_z_ulo, fl.w0_ygz_ulo] {
            spans.push((seg.offset, seg.len, None));
        }
        spans.retain(|&(_, len, _)| len != 0);
        spans.sort_unstable_by_key(|s| s.0);
        let mut end = 0;
        let mut cached = Vec::new();
        for (first, n, src) in spans {
            if first < end || first > fl.w0_total || n > fl.w0_total - first {
                return Err(ProveError::Unsupported);
            }
            // Alignment gaps are logical zeros, not literal zero digits.
            codes
                .cleared_range(end * 32, (first - end) * 32)
                .fill(0xc000c000);
            end = first + n;
            if let Some(src) = src {
                cached.push((first, src, job.upload(&[first as u32])));
            } else {
                fill_host(source, &mut codes, &mut live[first..end], first)?;
            }
        }
        codes
            .cleared_range(end * 32, (fl.w0_total - end) * 32)
            .fill(0xc000c000);
        fill_host(source, &mut codes, &mut live[fl.w0_total..], fl.w0_total)?;

        let flags = job
            .try_buffer(source.rings)
            .ok_or(ProveError::Unsupported)?;
        let mut cmd = job.commands(&pool);
        for (_, src, offset) in &cached {
            // SAFETY: each checked span has a complete signed allocation.
            // The SIMD group writes 64 codes and one flag per live ring.
            unsafe {
                cmd.dispatch(
                    Kernel::w0_codes,
                    &[&src.data, &codes, &flags, offset],
                    [src.len, 1, 1],
                );
            }
        }
        cmd.commit().wait();
        for (first, src, _) in cached {
            let end = first + src.len;
            // SAFETY: only the dispatched spans have initialized flags.
            let flags = unsafe { flags.read_range(first, src.len) };
            if flags.contains(&2) {
                return Err(ProveError::InvalidRow);
            }
            for (v, &flag) in live[first..end].iter_mut().zip(flags) {
                *v = flag != 0;
            }
        }
        drop(pool);
        drop(sources);
        encode(job, source, width, codes, live)
    }

    fn contract(self: Box<Self>, weights: &[E4; 64]) -> Proof<W0Projection> {
        let job = &self.job;
        let _pool = Pool::new();
        let w = job.upload(words(weights));
        let mut result = W0Projection::default();
        for (src, dst) in self.sources.iter().zip([&mut result.c, &mut result.z]) {
            let Some(src) = src else { continue };
            if !src.complete() {
                return Err(ProveError::Layout);
            }
            dst.resize(src.len, E4::ZERO);
            // SAFETY: contract exactly the unpadded rings. The output
            // mapping is synchronous and E4 has no padding.
            unsafe {
                output(job, dst, src.len, "w0_signed", |out, pool| {
                    let mut cmd = job.commands(pool);
                    cmd.dispatch(Kernel::w0_signed, &[&src.data, &w, out], [src.len, 1, 1]);
                    Ok(cmd.commit().wait())
                })?;
            }
        }
        Ok(result)
    }
}

#[test]
fn signed_w0_contraction() {
    use spliff_core::{field::signed60, PrivacyMode, P60};
    let engine = crate::MetalAmxEngine::try_new().unwrap();
    let job = engine.device.job(PrivacyMode::ZkStructuralZeroSkip);
    let mut cache = Cache::default();
    let weights = std::array::from_fn(|c| {
        let x = (c as u64).wrapping_mul(0x9e3779b97f4a7c15) % P60;
        E4([P60 - 1, x, P60 - 1 - x, x >> 27])
    });
    let ring = |i: usize| {
        std::array::from_fn(|k| match i % 5 {
            0 => i16::MIN,
            1 => i16::MAX,
            2 => 0,
            _ => (i * 419 + k * 7919) as i16,
        })
    };
    let lengths = [PCS_BLOCK + 1, 2 * PCS_BLOCK + 7];
    for (idx, len) in lengths.into_iter().enumerate() {
        cache.begin(&job, idx, len);
        for first in (0..len).step_by(PCS_BLOCK) {
            let rows: Vec<_> = (first..first + PCS_BLOCK).map(ring).collect();
            assert!(matches!(
                cache.stripe(first != 0, &rows),
                Err(ProveError::Layout)
            ));
            let (_, block) = cache.stripe(first == 0, &rows).unwrap().unwrap();
            assert_eq!(block, first / PCS_BLOCK);
        }
    }
    let result = cache.detach(job).unwrap().contract(&weights).unwrap();
    for (values, n) in [result.c, result.z].into_iter().zip(lengths) {
        assert_eq!(values.len(), n);
        for (i, v) in values.into_iter().enumerate() {
            let expected = weights.iter().zip(ring(i)).fold(E4::ZERO, |acc, (w, x)| {
                acc.add(w.scale(signed60(i128::from(x))))
            });
            assert_eq!(v, expected, "ring {i}");
        }
    }
    let dense = engine.device.job(PrivacyMode::ZkConstantTime);
    let mut cache = Cache::default();
    cache.begin(&dense, C, PCS_BLOCK);
    assert!(cache.detach(dense).is_none());
}
