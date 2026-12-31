//! Proof-local buffers for first-level digit stripes. The tree and W0
//! kernels read precisely the same signed shorts, with no second upload.
//! Z follows the verifier's segment lengths. For K <= 128 there is one
//! signed digit per challenge, with no high plane to cache or contract.
use super::*;
use spliff_core::E4;
use spliff_prover::stage1::{W0Projection, W0Source};

const RING: usize = size_of::<[i16; 64]>();

struct Digits {
    ptr: DevicePtr,
    len: usize,
    padded: usize,
    written: usize,
}

#[derive(Default)]
pub(super) struct Cache {
    // C and Z also feed the PM60 contraction. Y/G is B4-only.
    sources: [Option<Digits>; 3],
    active: Option<usize>,
}

// Hold only allocations across transcript barriers, never the mutex or context.
struct Pending<'a> {
    engine: &'a CudaAmpereEngine,
    privacy: PrivacyMode,
    cache: Cache,
}

impl W0Contraction for Pending<'_> {
    fn encode<'a>(
        self: Box<Self>,
        source: spliff_prover::stage1::DigitSource<'_>,
        width: usize,
        layout: &FoldedLayout,
    ) -> Proof<Box<dyn spliff_prover::stage1::DigitsHandle + 'a>>
    where
        Self: 'a,
    {
        let [Some(c), Some(z), yg] = self.cache.sources.each_ref().map(Option::as_ref) else {
            return Err(ProveError::Unsupported);
        };
        if self.privacy != PrivacyMode::ZkStructuralZeroSkip
            || c.written != c.padded
            || z.written != z.padded
            || c.len != layout.c_total
            || z.len != layout.z_total
        {
            return Err(ProveError::Unsupported);
        }
        let yg = yg.filter(|d| d.written == d.padded && d.len == layout.ygz_total);
        // The flag readback completes all source reads before the cache
        // is dropped. The returned handle owns its encoding independently.
        radix4::cached(
            self.engine,
            source,
            width,
            layout,
            c.ptr,
            z.ptr,
            yg.map(|d| d.ptr),
        )
    }

    fn contract(mut self: Box<Self>, weights: &[E4; 64]) -> Proof<W0Projection> {
        let mut gpu = self.engine.session.lock().map_err(|_| ProveError::Layout)?;
        let _ctx = gpu.d.bind().map_err(failure)?;
        gpu.touch(self.privacy);
        let prior = std::mem::take(&mut gpu.times);
        let result = self.cache.contract(&mut gpu, weights, self.privacy);
        gpu.finish_phase("contraction", prior);
        // Keep the lock through cleanup and surface a failed wipe to the caller.
        let own = self.cache.release(&mut gpu);
        let scratch = gpu.scrub();
        own.and(scratch).map_err(failure)?;
        result.map_err(failure)
    }
}

impl Drop for Pending<'_> {
    // Also release retained digits if the proof stops before contraction.
    fn drop(&mut self) {
        if self.cache.sources.iter().all(Option::is_none) {
            return;
        }
        let mut gpu = self.engine.session.lock().unwrap_or_else(|e| e.into_inner());
        gpu.touch(self.privacy);
        let cleared = gpu.d.bind().and_then(|_ctx| {
            let own = self.cache.release(&mut gpu);
            own.and(gpu.scrub())
        });
        if let Err(msg) = cleared {
            eprintln!("CUDA W0 cache could not clear device memory: {msg}");
        }
    }
}

impl Cache {
    pub fn detach<'a>(
        &mut self,
        engine: &'a CudaAmpereEngine,
        privacy: PrivacyMode,
    ) -> Option<Box<dyn W0Contraction + 'a>> {
        if self.sources.iter().all(Option::is_none) {
            return None;
        }
        Some(Box::new(Pending {
            engine,
            privacy,
            cache: std::mem::take(self),
        }))
    }

    pub fn select(&mut self, gpu: &mut Session, source: W0Source, len: usize) -> bool {
        self.select_index(gpu, source as usize, len)
    }

    pub fn select_yg(&mut self, gpu: &mut Session, len: usize) {
        self.select_index(gpu, 2, len);
    }

    fn select_index(&mut self, gpu: &mut Session, index: usize, len: usize) -> bool {
        self.active = None;
        if self.sources[index].is_some() || len == 0 || gpu.d.function(c"splf_contract_w0").is_err()
        {
            return false;
        }
        let Some(padded) = len.checked_next_multiple_of(2048) else {
            return false;
        };
        let Some(bytes) = padded.checked_mul(RING) else {
            return false;
        };
        // Keep the ordinary stripe path for oversized inputs and devices
        // without enough free memory for a complete source.
        if bytes > 2 << 30 {
            return false;
        }
        let Ok(ptr) = gpu.d.alloc(bytes) else {
            return false;
        };
        self.sources[index] = Some(Digits {
            ptr,
            len,
            padded,
            written: 0,
        });
        self.active = Some(index);
        true
    }

    pub fn stripe(&mut self, scratch: DevicePtr, count: usize, first: bool) -> Result<DevicePtr> {
        let Some(i) = self.active else {
            return Ok(scratch);
        };
        let d = self.sources[i].as_mut().unwrap();
        if first != (d.written == 0) || count > d.padded - d.written {
            return Err("out-of-order W0 stripe".into());
        }
        let ptr = d.ptr + (d.written * RING) as u64;
        d.written += count;
        if d.written == d.padded {
            self.active = None;
        }
        Ok(ptr)
    }

    pub fn contract(
        &self,
        gpu: &mut Session,
        weights: &[E4; 64],
        privacy: PrivacyMode,
    ) -> Result<W0Projection> {
        for source in &self.sources {
            if let Some(d) = source {
                if d.written != d.padded {
                    return Err("incomplete W0 source".into());
                }
            }
        }
        let kernel = gpu.d.function(c"splf_contract_w0")?;
        let sparse = u32::from(privacy == PrivacyMode::ZkStructuralZeroSkip);
        let limbs: [u32; 512] = std::array::from_fn(|i| {
            (weights[i / 2 % 64].0[i / 128] >> (32 * (i % 2))) as u32
        });
        gpu.begin()?;
        gpu.stage_copy(gpu.program, &limbs)?;
        gpu.times.upload_bytes += (4 * limbs.len()) as u64;
        let mut result = W0Projection::default();
        for (source, out) in self.sources.iter().zip([&mut result.c, &mut result.z]) {
            let Some(d) = source else {
                continue;
            };
            out.reserve_exact(d.len);
            const BATCH: usize = RING_BYTES / size_of::<E4>();
            for first in (0..d.len).step_by(BATCH) {
                let n = BATCH.min(d.len - first) as u32;
                let ptr = d.ptr + (first * RING) as u64;
                gpu.start_interval("splf_contract_w0")?;
                launch!(gpu,@kernel,[n.div_ceil(8),1,1],256,ptr,gpu.program,gpu.ring,n,sparse);
                gpu.end_interval()?;
                let words = gpu.read(gpu.ring, n as usize * 8)?;
                out.extend(words.chunks_exact(8).map(|v| {
                    E4(std::array::from_fn(|i| {
                        u64::from(v[2 * i]) | (u64::from(v[2 * i + 1]) << 32)
                    }))
                }));
            }
        }
        gpu.complete();
        Ok(result)
    }

    /// Release retained digits under the originating proof’s privacy policy.
    pub fn release(&mut self, gpu: &mut Session) -> Result<()> {
        self.active = None;
        let buffers: Vec<_> = self
            .sources
            .iter_mut()
            .filter_map(Option::take)
            .map(|d| d.ptr)
            .collect();
        gpu.retire_buffers(&buffers)
    }
}

#[test]
#[ignore = "requires sm_86 CUDA and freshly compiled PTX"]
fn signed_w0_contraction() {
    use spliff_core::{field::signed60, P60};
    let engine = CudaAmpereEngine::try_new().unwrap();
    let mut gpu = engine.session.lock().unwrap();
    let _ctx = gpu.d.bind().unwrap();
    let mut cache = Cache::default();
    let weights = std::array::from_fn(|c| {
        let x = (c as u64).wrapping_mul(0x9e3779b97f4a7c15) % P60;
        E4([P60 - 1, x, P60 - 1 - x, x >> 27])
    });
    let digit = |ring: usize, c: usize| match ring % 5 {
        0 => i16::MIN,
        1 => i16::MAX,
        2 => 0,
        _ => (ring * 419 + c * 7919) as i16,
    };
    // Distinct lengths, odd tail, several uploads, one source crossing
    // the readback boundary. No padded rings should be returned.
    let lengths = [2049, RING_BYTES / size_of::<E4>() + 3];
    for (src, len) in [W0Source::C, W0Source::Z].into_iter().zip(lengths) {
        assert!(cache.select(&mut gpu, src, len));
        let padded = len.next_multiple_of(2048);
        for first in (0..padded).step_by(65536) {
            let n = (padded - first).min(65536);
            let ptr = cache.stripe(gpu.ring, n, first == 0).unwrap();
            let words: Vec<_> = (0..n * 32)
                .map(|j| {
                    let ring = first + j / 32;
                    let c = 2 * (j % 32);
                    digit(ring, c) as u16 as u32 | ((digit(ring, c + 1) as u16 as u32) << 16)
                })
                .collect();
            gpu.setup_copy(ptr, &words).unwrap();
        }
    }
    let result = cache
        .contract(&mut gpu, &weights, PrivacyMode::ZkStructuralZeroSkip)
        .unwrap();
    let dense = cache
        .contract(&mut gpu, &weights, PrivacyMode::ZkConstantTime)
        .unwrap();
    assert_eq!(result.c, dense.c);
    assert_eq!(result.z, dense.z);
    cache.release(&mut gpu).unwrap();
    for (values, n) in [result.c, result.z].into_iter().zip(lengths) {
        assert_eq!(values.len(), n);
        for i in (0..n).step_by(113).chain([0, 1, 2, n - 1]) {
            let expected = weights.iter().enumerate().fold(E4::ZERO, |sum, (c, w)| {
                sum.add(w.scale(signed60(i128::from(digit(i, c)))))
            });
            assert_eq!(values[i], expected, "ring {i}");
        }
    }
}
