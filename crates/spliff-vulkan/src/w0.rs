//! The bottom PCS stripe and the later W0 projection share one upload.
//! Only the digit allocations survive the trace lease until the
//! coefficient weights are known.
use crate::{
    device::{self, Lease, Storage},
    resident::{decode, encode, failure, Proof},
    VulkanRdnaEngine,
};
use spliff_core::{PrivacyMode, E4};
use spliff_prover::{
    stage1::{
        BlockSpectrum, DigitSource, DigitsHandle, FoldedLayout, W0Contraction, W0Projection,
        W0Source, S1_RANK,
    },
    ProveError::{Layout, Unsupported},
};

const BLOCK: usize = 2048;
#[cfg(test)]
const _: () = assert!(BLOCK == spliff_verify::pcs::PCS_BLOCK);
const STRIPE: usize = 64 * BLOCK;
const KEY: usize = BLOCK * S1_RANK;
const INPUT: u32 = (KEY * 256) as u32;
const SPECTRUM: u32 = INPUT + (STRIPE * 32) as u32;
// Bound the live frequency matrix to 32 MiB. Reuse it across the
// 16 MiB input stripe, leaving each block's products disjoint.
const TILE: u32 = 16;
const FLAGS: u32 = SPECTRUM + TILE * BLOCK as u32 * 256;
const OUT: u32 = FLAGS + TILE * BLOCK as u32;
const _: () = assert!(OUT + 64 * S1_RANK as u32 * 256 <= device::ARENA_WORDS);

/// The next tree level contains signed radix digits. Reuse the checked
/// tree batch with the key uploaded only on the first stripe.
pub(super) fn upper(
    engine: &VulkanRdnaEngine,
    key: &[[u64; 128]],
    rings: &[[i32; 64]],
) -> Proof<Vec<BlockSpectrum>> {
    if key.len() != KEY || rings.is_empty() || !rings.len().is_multiple_of(BLOCK) {
        return Err(Unsupported);
    }
    let mut gpu = Lease::new(&engine.gpu, PrivacyMode::ZkStructuralZeroSkip).map_err(failure)?;
    let mut cache = Cache::default();
    let mut result = Vec::with_capacity(rings.len() / BLOCK);
    let mut stripe = vec![[0i16; 64]; rings.len().min(STRIPE)];
    for (j, chunk) in rings.chunks(STRIPE).enumerate() {
        let packed = &mut stripe[..chunk.len()];
        for (to, &from) in packed
            .as_flattened_mut()
            .iter_mut()
            .zip(chunk.as_flattened())
        {
            *to = i16::try_from(from).map_err(|_| Unsupported)?;
        }
        result.extend(cache.batch(&mut gpu, (j == 0).then_some(key), packed)?);
    }
    Ok(result)
}

/// Commit the signed bytes of each non-leaf radix-four level directly.
/// The prepared key stays in the arena across stripes. Zero-extend only
/// the partial block at the end, never a logical zero's biased encoding.
pub fn blocks(
    engine: &VulkanRdnaEngine,
    key: &[[u64; 128]],
    digits: &[i8],
    privacy: PrivacyMode,
) -> Proof<Vec<BlockSpectrum>> {
    if key.len() != KEY || !digits.len().is_multiple_of(64) {
        return Err(Layout);
    }
    let mut gpu = Lease::new(&engine.gpu, privacy).map_err(failure)?;
    if !gpu.int64 {
        return Err(Unsupported);
    }
    let mut result = Vec::with_capacity(digits.len().div_ceil(BLOCK * 64));
    for (i, chunk) in digits.chunks(STRIPE * 64).enumerate() {
        let start = if i == 0 {
            gpu.upload_u64(key.as_flattened());
            0
        } else {
            INPUT
        };
        let end = INPUT + (chunk.len() / 4) as u32;
        let count = chunk.len().div_ceil(BLOCK * 64) as u32;
        let padded = INPUT + count * BLOCK as u32 * 16;
        gpu.upload_bytes(INPUT, chunk);
        gpu.begin(start..end, end..padded).map_err(failure)?;
        gpu.stamp(1);
        let range = products(&gpu, count, 8)?;
        result.extend(spectra(gpu.read(range)));
    }
    Ok(result)
}

fn products(gpu: &Lease<'_>, blocks: u32, bits: u32) -> Proof<std::ops::Range<u32>> {
    let mode = gpu.zero_skip();
    for first in (0..blocks).step_by(TILE as usize) {
        let count = (blocks - first).min(TILE);
        let src = INPUT + first * BLOCK as u32 * 2 * bits;
        let dst = OUT + first * S1_RANK as u32 * 256;
        if first != 0 {
            gpu.barrier();
        }
        // Each workgroup transforms four rings in independent waves.
        gpu.dispatch(
            device::SPECTRUM,
            &[src, bits, SPECTRUM, 0, mode, FLAGS],
            BLOCK as u32 / 4,
            count,
        );
        gpu.barrier();
        gpu.dispatch(
            device::TREE_DOT,
            &[SPECTRUM, dst, S1_RANK as u32, mode, FLAGS],
            count,
            S1_RANK as u32,
        );
    }
    let range = OUT..OUT + blocks * S1_RANK as u32 * 256;
    gpu.finish(range.clone()).map_err(failure)?;
    Ok(range)
}

pub(crate) fn spectra(words: &[u32]) -> impl Iterator<Item = BlockSpectrum> + '_ {
    words
        .chunks_exact(S1_RANK * 256)
        .map(|v| std::array::from_fn(|r| std::array::from_fn(|i| decode(&v[256 * r + 2 * i..]))))
}

struct Source<'a> {
    storage: Storage<'a>,
    len: usize,
    written: usize,
}

#[derive(Default)]
pub struct Cache<'a> {
    // C and Z also serve PM60. Only B4 needs the Y/G tree.
    sources: [Option<Source<'a>>; 3],
    next: Option<(usize, usize)>,
    initialized: bool,
}

impl<'a> Cache<'a> {
    pub fn select(&mut self, source: W0Source, len: usize) {
        self.next = Some((source as usize, len));
        self.initialized = false;
    }

    pub fn select_yg(&mut self, len: usize) {
        self.next = Some((2, len));
        self.initialized = false;
    }

    pub fn invalidate(&mut self) {
        self.initialized = false;
    }

    pub fn take_storages(&mut self) -> Vec<Storage<'a>> {
        self.next = None;
        self.sources
            .iter_mut()
            .filter_map(Option::take)
            .map(|s| s.storage)
            .collect()
    }

    pub fn batch(
        &mut self,
        gpu: &mut Lease<'a>,
        key: Option<&[[u64; 128]]>,
        digits: &[[i16; 64]],
    ) -> Proof<Vec<[[u64; 128]; S1_RANK]>> {
        if !gpu.int64 {
            return Err(Unsupported);
        }
        let n = digits.len();
        if n == 0
            || n > STRIPE
            || n % BLOCK != 0
            || key.is_some_and(|k| k.len() != KEY)
            || (key.is_none() && !self.initialized)
        {
            return Err(Layout);
        }
        self.initialized = false;
        let start = if let Some(key) = key {
            gpu.upload_u64(key.as_flattened());
            if let Some((index, len)) = self.next {
                if self.sources[index].is_some() {
                    return Err(Layout);
                }
                if let Some(storage) = len
                    .checked_next_multiple_of(BLOCK)
                    .and_then(|m| m.checked_mul(32))
                    .and_then(|words| gpu.alloc(words).ok())
                {
                    self.sources[index] = Some(Source {
                        storage,
                        len,
                        written: 0,
                    });
                } else {
                    // Retention is optional. An absent source is projected by the host.
                    self.next = None;
                }
            }
            0
        } else {
            INPUT
        };
        let end = gpu
            .upload_digits(INPUT, digits.as_flattened())
            .map_err(failure)?;
        gpu.begin(start..end, 0..0).map_err(failure)?;
        gpu.stamp(1);
        if let Some((index, len)) = self.next {
            let d = self.sources[index].as_ref().ok_or(Layout)?;
            if d.written + n > len.next_multiple_of(BLOCK) {
                return Err(Layout);
            }
            gpu.store(&d.storage, (d.written * 32) as u32, INPUT..end);
        }
        let range = products(gpu, (n / BLOCK) as u32, 16)?;
        self.initialized = true;
        if let Some((index, len)) = self.next {
            let d = self.sources[index].as_mut().ok_or(Layout)?;
            d.written += n;
            if d.written == len.next_multiple_of(BLOCK) {
                self.next = None;
            }
        }
        Ok(spectra(gpu.read(range)).collect())
    }

    pub fn detach(
        &mut self,
        engine: &'a VulkanRdnaEngine,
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
}

struct Pending<'a> {
    engine: &'a VulkanRdnaEngine,
    privacy: PrivacyMode,
    cache: Cache<'a>,
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        let storages = self.cache.take_storages();
        if storages.is_empty() {
            return;
        }
        match Lease::new(&self.engine.gpu, self.privacy) {
            Ok(gpu) => {
                if let Err(msg) = gpu.release_all(storages) {
                    eprintln!("Vulkan W0 cache could not clear device memory: {msg}");
                }
            }
            Err(msg) => {
                eprintln!("Vulkan W0 cache could not acquire queue to clear device memory: {msg}");
            }
        }
    }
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
        if self.privacy != PrivacyMode::ZkStructuralZeroSkip {
            return Err(Unsupported);
        }
        let lengths = [fl.c_total, fl.z_total, fl.ygz_total];
        let [c, z, yg] = std::array::from_fn(|i| {
            self.cache.sources[i]
                .as_ref()
                .filter(|d| d.len == lengths[i] && d.written == d.len.next_multiple_of(BLOCK))
                .map(|d| &d.storage)
        });
        let (Some(c), Some(z)) = (c, z) else {
            return Err(Unsupported);
        };
        crate::digits::cached(self.engine, source, width, fl, c, z, yg)
    }

    fn contract(mut self: Box<Self>, weights: &[E4; 64]) -> Proof<W0Projection> {
        let mut gpu = Lease::new(&self.engine.gpu, self.privacy).map_err(failure)?;
        let mode = gpu.zero_skip();
        let result = (|| {
            gpu.upload(0, &encode(weights.iter().flat_map(|v| v.0)));
            let mut result = W0Projection::default();
            for (d, out) in self
                .cache
                .sources
                .iter()
                .zip([&mut result.c, &mut result.z])
            {
                let Some(d) = d else { continue };
                if d.written != d.len.next_multiple_of(BLOCK) {
                    return Err(Layout);
                }
                gpu.bind_aux(Some(&d.storage));
                out.reserve_exact(d.len);
                for first in (0..d.len).step_by(1 << 20) {
                    let n = (d.len - first).min(1 << 20) as u32;
                    gpu.begin(0..512, 0..0).map_err(failure)?;
                    gpu.stamp(1);
                    gpu.dispatch(
                        device::SPECTRUM,
                        &[first as u32 * 32, 0, 512, n, mode, 0],
                        n.div_ceil(32),
                        1,
                    );
                    let range = 512..512 + n * 8;
                    gpu.finish(range.clone()).map_err(failure)?;
                    out.extend(
                        gpu.read(range)
                            .chunks_exact(8)
                            .map(|v| E4(std::array::from_fn(|i| decode(&v[2 * i..])))),
                    );
                }
            }
            Ok(result)
        })();
        gpu.bind_aux(None);
        gpu.release_all(self.cache.take_storages())
            .map_err(failure)?;
        result
    }
}
