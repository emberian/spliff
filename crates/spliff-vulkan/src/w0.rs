//! The bottom PCS stripe and the later W0 projection share one upload.
//! Only the digit allocations survive the trace lease, so lookup can
//! freely use the same queue before the coefficient weights are known.
use crate::{
    device::{self, Lease, Storage},
    resident::{decode, encode, failure, Proof},
    VulkanRdnaEngine,
};
use spliff_core::{
    field::{mul60, pow60, TWISTS, ZETA16},
    E4,
};
use spliff_prover::{
    stage1::{W0Contraction, W0Projection, W0Source, S1_RANK},
    ProveError::{Layout, Unsupported},
};

const BLOCK: usize = 2048;
const STRIPE: usize = 64 * BLOCK;
const KEY: usize = BLOCK * S1_RANK;
const BASIS: u32 = (KEY * 256) as u32;
const INPUT: u32 = BASIS + 64 * 256;
const SPECTRUM: u32 = INPUT + (STRIPE * 32) as u32;
// Bound the live frequency matrix to 32 MiB. Reuse it across the
// 16 MiB input stripe, leaving each block's products disjoint.
const TILE: u32 = 16;
const OUT: u32 = SPECTRUM + TILE * BLOCK as u32 * 256;
const _: () = assert!(OUT + 64 * S1_RANK as u32 * 256 <= device::ARENA_WORDS);

struct Source<'a> {
    storage: Storage<'a>,
    len: usize,
    written: usize,
}

#[derive(Default)]
pub struct Cache<'a> {
    sources: [Option<Source<'a>>; 2],
    next: Option<(usize, usize)>,
    initialized: bool,
}

impl<'a> Cache<'a> {
    pub fn select(&mut self, source: W0Source, len: usize) {
        self.next = Some((source as usize, len));
        self.initialized = false;
    }

    pub fn batch(
        &mut self,
        gpu: &Lease<'a>,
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
        let start = if let Some(key) = key {
            let mut data = encode(key.iter().flatten().copied());
            for c in 0..64 {
                for &twist in &TWISTS {
                    for i in 0u32..16 {
                        let f = u64::from(i.reverse_bits() >> 28);
                        let w = mul60(pow60(twist, c / 8), pow60(ZETA16, f * (c % 8)));
                        data.extend([w as u32, (w >> 32) as u32]);
                    }
                }
            }
            gpu.upload(0, &data);
            self.initialized = true;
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
                    self.next = None;
                }
            }
            0
        } else {
            INPUT
        };
        let packed: Vec<_> = digits
            .as_flattened()
            .chunks_exact(2)
            .map(|v| v[0] as u16 as u32 | ((v[1] as u16 as u32) << 16))
            .collect();
        gpu.upload(INPUT, &packed);
        let end = INPUT + packed.len() as u32;
        gpu.begin(start..end, 0..0).map_err(failure)?;
        gpu.stamp(1);
        if let Some((index, len)) = self.next {
            let d = self.sources[index].as_mut().ok_or(Layout)?;
            if d.written + n > len.next_multiple_of(BLOCK) {
                return Err(Layout);
            }
            gpu.store(&d.storage, (d.written * 32) as u32, INPUT..end);
            d.written += n;
            if d.written == len.next_multiple_of(BLOCK) {
                self.next = None;
            }
        }
        let blocks = (n / BLOCK) as u32;
        for first in (0..blocks).step_by(TILE as usize) {
            let count = (blocks - first).min(TILE);
            let src = INPUT + first * BLOCK as u32 * 32;
            let dst = OUT + first * S1_RANK as u32 * 256;
            if first != 0 {
                gpu.barrier();
            }
            gpu.dispatch(
                device::SPECTRUM,
                &[src, BASIS, SPECTRUM, 0],
                BLOCK as u32,
                count,
            );
            gpu.barrier();
            gpu.dispatch(
                device::TREE_DOT,
                &[SPECTRUM, dst, S1_RANK as u32],
                count,
                S1_RANK as u32,
            );
        }
        let range = OUT..OUT + blocks * S1_RANK as u32 * 256;
        gpu.finish(range.clone()).map_err(failure)?;
        Ok(gpu
            .read(range)
            .chunks_exact(S1_RANK * 256)
            .map(|v| {
                std::array::from_fn(|r| std::array::from_fn(|i| decode(&v[256 * r + 2 * i..])))
            })
            .collect())
    }
    pub fn detach(self, engine: &'a VulkanRdnaEngine) -> Option<Box<dyn W0Contraction + 'a>> {
        if self.sources.iter().all(Option::is_none) {
            return None;
        }
        Some(Box::new(Pending {
            engine,
            cache: self,
        }))
    }
}

struct Pending<'a> {
    engine: &'a VulkanRdnaEngine,
    cache: Cache<'a>,
}

impl W0Contraction for Pending<'_> {
    fn contract(self: Box<Self>, weights: &[E4; 64]) -> Proof<W0Projection> {
        let gpu = Lease::new(&self.engine.gpu).map_err(failure)?;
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
            gpu.bind(1, Some(&d.storage));
            out.reserve_exact(d.len);
            for first in (0..d.len).step_by(1 << 20) {
                let n = (d.len - first).min(1 << 20) as u32;
                gpu.begin(0..512, 0..0).map_err(failure)?;
                gpu.stamp(1);
                gpu.dispatch(
                    device::SPECTRUM,
                    &[first as u32 * 32, 0, 512, n],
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
    }
}
