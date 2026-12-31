//! Each logical ring stores 64 biased u16 codes in 32 words. Arithmetic
//! still counts eight 64-digit rings per logical ring. Only the byte-oriented
//! fold and the download ABI expand the codes into signed bytes.
use crate::{
    device::{self, Lease, Storage, ARENA_WORDS},
    radix4,
    resident::{failure, Proof},
    w0, VulkanRdnaEngine,
};
use spliff_core::{PrivacyMode, E4};
use spliff_prover::{
    stage1::{
        range_pitch, BlockSpectrum, DigitRange, DigitSource, DigitsHandle, Radix4Weights, W0Bind,
        W0Gram, W0Linear, S1_RANK,
    },
    ProveError::{Layout, Response, Unsupported},
};
use spliff_verify::pcs::layers::MAX_BLOCKS;

mod range;
mod retained;
mod stage2;
pub(super) use retained::cached;

const MAX_SHARD: usize = 1 << 20;
const MODE: PrivacyMode = PrivacyMode::ZkStructuralZeroSkip;
const PRODUCT: u32 = S1_RANK as u32 * 256;
const MAX_LOGICAL_RINGS: usize = 1 << 25;
const CODE_WORDS: usize = 32;
const _: () = assert!(MAX_SHARD * CODE_WORDS <= ARENA_WORDS as usize);

struct Shard<'a> {
    bytes: Storage<'a>,
    rings: u32,
    // Only complete blocks of logical zeros can share an image.
    ids: Vec<u32>,
    map: Vec<usize>,
}

struct Digits<'a> {
    engine: &'a VulkanRdnaEngine,
    shards: Vec<Shard<'a>>,
    index: std::sync::OnceLock<Vec<usize>>,
    width: u32,
    narrow: bool,
    capacity: usize,
    pitch: usize,
    live: Vec<bool>,
}

fn allocate<'a>(
    engine: &'a VulkanRdnaEngine,
    rings: usize,
    width: usize,
    capacity: usize,
    pitch: usize,
) -> Proof<(usize, Vec<Storage<'a>>)> {
    if !matches!(width, 1024 | 2048 | 4096 | 8192)
        || !(1..=MAX_LOGICAL_RINGS).contains(&rings)
        || rings > width / 8 * MAX_BLOCKS
    {
        return Err(Unsupported);
    }
    // Leave space for the larger range workspace even on devices with
    // small maxStorageBufferRange. Each logical ring has eight digit rings.
    let gpu = Lease::new(&engine.gpu, MODE).map_err(failure)?;
    if !gpu.int64 {
        return Err(Unsupported);
    }
    let capacity = range::shard_capacity(capacity, width / 8, pitch, gpu.storage_limit())?;
    let storage = (0..rings)
        .step_by(capacity)
        .map(|i| {
            gpu.alloc((rings - i).min(capacity) * CODE_WORDS)
                .map_err(|_| Unsupported)
        })
        .collect::<Proof<Vec<_>>>()?;
    Ok((capacity, storage))
}

fn shard<'a>(bytes: Storage<'a>, live: &[bool], width: usize) -> Shard<'a> {
    let mut ids = Vec::new();
    let mut zero = None;
    let map = live
        .chunks(width / 8)
        .enumerate()
        .map(|(i, group)| {
            let slot = ids.len();
            if group.len() == width / 8 && !group.contains(&true) {
                if let Some(s) = zero {
                    return s;
                }
                zero = Some(slot);
            }
            ids.push(i as u32);
            slot
        })
        .collect();
    Shard {
        bytes,
        rings: live.len() as u32 * 8,
        ids,
        map,
    }
}

pub(super) fn upload<'a>(
    engine: &'a VulkanRdnaEngine,
    source: DigitSource<'_>,
    width: usize,
    privacy: PrivacyMode,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    if privacy != MODE {
        return Err(Unsupported);
    }
    upload_sharded(engine, source, width, MAX_SHARD)
}

pub(super) fn upload_sharded<'a>(
    engine: &'a VulkanRdnaEngine,
    source: DigitSource<'_>,
    width: usize,
    limit: usize,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    upload_with_pitch(engine, source, width, limit, range_pitch(16))
}

fn upload_with_pitch<'a>(
    engine: &'a VulkanRdnaEngine,
    source: DigitSource<'_>,
    width: usize,
    limit: usize,
    pitch: usize,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    let (capacity, storage) = allocate(engine, source.rings, width, limit, pitch)?;
    // The reader uses Rayon and can re-enter an engine. Do not hold the
    // queue while reading and validating the signed coefficients.
    // Materialize only one shard, even when the full layer spans millions
    // of rings. The final shard may end in a partial block.
    let mut live = Vec::with_capacity(source.rings);
    let mut shards = Vec::with_capacity(storage.len());
    let mut storage = storage.into_iter();
    source.stripes(capacity, |first, rows| {
        let bytes = storage.next().ok_or(Layout)?;
        live.extend(rows.iter().map(|r| *r != [0; 64]));
        let gpu = Lease::new(&engine.gpu, MODE).map_err(failure)?;
        gpu.bind_aux(Some(&bytes));
        const BATCH: usize = 1 << 16;
        for (i, chunk) in rows.chunks(BATCH).enumerate() {
            let end = gpu
                .upload_digits(0, chunk.as_flattened())
                .map_err(failure)?;
            gpu.begin(0..end, 0..0).map_err(failure)?;
            gpu.stamp(1);
            gpu.dispatch(
                device::DIGIT_ENCODE,
                &[
                    (i * BATCH * 64) as u32,
                    source.narrow as u32,
                    chunk.len() as u32 * 64,
                    0,
                ],
                chunk.len().div_ceil(4) as u32,
                1,
            );
            gpu.finish(0..0).map_err(failure)?;
        }
        shards.push(shard(bytes, &live[first..], width));
        Ok(())
    })?;
    Ok(Box::new(Digits {
        engine,
        shards,
        index: Default::default(),
        width: width as u32,
        narrow: source.narrow,
        capacity,
        pitch,
        live,
    }))
}

impl DigitsHandle for Digits<'_> {
    fn gram(&self, input: &W0Gram<'_>, bind: &mut W0Bind<'_>) -> Proof<[E4; 2]> {
        stage2::gram(self, input, bind)
    }

    fn linear(&self, input: &W0Linear<'_>, bind: &mut W0Bind<'_>) -> Proof<[E4; 2]> {
        stage2::linear(self, input, bind)
    }

    fn b4_adjoint(&self, shifted: &[[E4; 256]], u: &[E4; 64]) -> Proof<Vec<[E4; 256]>> {
        stage2::adjoint(self, shifted, u)
    }

    fn download(&self, out: &mut [i8]) -> Proof<()> {
        if out.len() != self.live.len() * 512 {
            return Err(Layout);
        }
        let mut gpu = Lease::new(&self.engine.gpu, MODE).map_err(failure)?;
        for (shard, dst) in self.shards.iter().zip(out.chunks_mut(self.capacity * 512)) {
            let n = (dst.len() / 16) as u32;
            gpu.begin(0..0, 0..0).map_err(failure)?;
            gpu.stamp(1);
            gpu.load(&shard.bytes, 0..n, 0);
            gpu.finish(0..n).map_err(failure)?;
            for (chunk, &word) in dst.chunks_exact_mut(16).zip(gpu.read(0..n)) {
                for (i, d) in chunk.iter_mut().enumerate() {
                    *d = ((word >> (2 * i)) & 3) as i8 - 2;
                }
            }
        }
        Ok(())
    }

    fn blocks(&self, key: &[[u64; 128]]) -> Proof<Vec<BlockSpectrum>> {
        let (rows, map) = self.indexed_blocks(key)?;
        Ok(match map {
            None => rows,
            Some(ids) => ids.iter().map(|&i| rows[i]).collect(),
        })
    }

    fn upper_blocks(&self, key: &[[u64; 128]], rings: &[[i32; 64]]) -> Proof<Vec<BlockSpectrum>> {
        w0::upper(self.engine, key, rings)
    }

    fn indexed_blocks(&self, key: &[[u64; 128]]) -> Proof<(Vec<BlockSpectrum>, Option<&[usize]>)> {
        let stride = key.len() / S1_RANK;
        if key.len() != stride * S1_RANK
            || !matches!(stride, 2048 | 4096 | 8192)
            || stride < self.width as usize
        {
            return Err(Unsupported);
        }
        // Reuse 32 MiB of spectra and one flag per ring between tiles.
        const TILE: u32 = 32768;
        let mut gpu = Lease::new(&self.engine.gpu, MODE).map_err(failure)?;
        let ids = gpu.upload_u64(key.as_flattened());
        let spec = ids + MAX_BLOCKS as u32;
        let flags = spec + TILE * 256;
        let partial = flags + TILE;
        let out = partial + (TILE / 256) * PRODUCT;
        let count: usize = self.shards.iter().map(|s| s.ids.len()).sum();
        let mut result = Vec::with_capacity(count);
        for (j, shard) in self.shards.iter().enumerate() {
            gpu.bind_aux(Some(&shard.bytes));
            gpu.upload(ids, &shard.ids);
            for (page, batch) in shard.ids.chunks(512).enumerate() {
                let end = ids + shard.ids.len() as u32;
                let upload = match (j, page) {
                    (0, 0) => 0..end,
                    (_, 0) => ids..end,
                    _ => 0..0,
                };
                gpu.begin(upload, 0..0).map_err(failure)?;
                gpu.stamp(1);
                let tile = TILE / self.width;
                for first in (0..batch.len() as u32).step_by(tile as usize) {
                    let n = tile.min(batch.len() as u32 - first);
                    let index = ids + page as u32 * 512 + first;
                    gpu.dispatch(
                        device::SPECTRUM,
                        &[index, self.width, spec, shard.rings, 2, flags],
                        self.width / 4,
                        n,
                    );
                    gpu.barrier();
                    gpu.dispatch(
                        device::DIGIT_DOT,
                        &[
                            spec,
                            partial,
                            self.width,
                            stride as u32,
                            S1_RANK as u32,
                            flags,
                        ],
                        n * self.width / 256,
                        S1_RANK as u32,
                    );
                    gpu.barrier();
                    gpu.dispatch(
                        device::DIGIT_DOT,
                        &[
                            partial,
                            out + first * PRODUCT,
                            self.width,
                            0,
                            S1_RANK as u32,
                            0,
                        ],
                        n,
                        S1_RANK as u32,
                    );
                    gpu.barrier();
                }
                let range = out..out + batch.len() as u32 * PRODUCT;
                gpu.finish(range.clone()).map_err(failure)?;
                result.extend(w0::spectra(gpu.read(range)));
            }
        }
        // A representative's index is relative to its shard. Return the
        // global ordering without duplicating a 12 KiB spectrum per repeat.
        let index = (count < self.live.len().div_ceil(self.width as usize / 8)).then(|| {
            self.index
                .get_or_init(|| {
                    let mut base = 0;
                    let mut map = Vec::new();
                    for shard in &self.shards {
                        map.extend(shard.map.iter().map(|&i| base + i));
                        base += shard.ids.len();
                    }
                    map
                })
                .as_slice()
        });
        Ok((result, index))
    }

    fn partials(&self, weights: &[E4]) -> Proof<Vec<[E4; 64]>> {
        if weights.len() != self.width as usize {
            return Err(Layout);
        }
        let mut gpu = Lease::new(&self.engine.gpu, MODE).map_err(failure)?;
        let mut result = Vec::new();
        for shard in &self.shards {
            gpu.bind_aux(Some(&shard.bytes));
            let ids = gpu.upload_e4(0, weights);
            gpu.upload(ids, &shard.ids);
            let n = shard.ids.len() as u32;
            let dst = ids + n;
            gpu.begin(0..dst, 0..0).map_err(failure)?;
            gpu.stamp(1);
            gpu.dispatch(
                device::DIGIT_PARTIAL,
                &[ids, self.width, shard.rings, dst],
                n,
                1,
            );
            let range = dst..dst + n * 512;
            gpu.finish(range.clone()).map_err(failure)?;
            let words = gpu.read(range);
            let unique: Vec<[E4; 64]> = words
                .chunks_exact(512)
                .map(|v| std::array::from_fn(|i| radix4::read(&v[8 * i..])))
                .collect();
            result.extend(shard.map.iter().map(|&i| unique[i]));
        }
        Ok(result)
    }

    fn fold(&self, coins: &[[i8; 64]], out: &mut [[i64; 64]]) -> Proof<()> {
        if out.len() != self.width as usize
            || coins.len() != self.live.len().div_ceil(self.width as usize / 8)
            || coins.as_flattened().iter().any(|c| c.unsigned_abs() > 2)
        {
            return Err(Layout);
        }
        let mut gpu = Lease::new(&self.engine.gpu, MODE).map_err(failure)?;
        let tile = self.capacity * 8 / self.width as usize;
        let packed = tile as u32 * 16;
        let partial = (packed + tile as u32 * 128).max(self.width * 64);
        let splits = (coins.len() as u32).div_ceil(32).min(16);
        for (j, (shard, chunk)) in self.shards.iter().zip(coins.chunks(tile)).enumerate() {
            gpu.bind_aux(Some(&shard.bytes));
            let n = chunk.len() as u32;
            gpu.upload_bytes(0, chunk.as_flattened());
            gpu.begin(0..n * 16, 0..0).map_err(failure)?;
            gpu.stamp(1);
            let params = |pass| {
                [
                    pass,
                    n,
                    self.width,
                    shard.rings,
                    packed,
                    partial,
                    splits,
                    (j != 0) as u32,
                ]
            };
            gpu.dispatch(device::DIGIT_FOLD, &params(0), n, 1);
            gpu.barrier();
            gpu.dispatch(device::DIGIT_FOLD, &params(1), self.width / 8, splits);
            if j + 1 == self.shards.len() {
                gpu.barrier();
                gpu.dispatch(device::DIGIT_FOLD, &params(2), self.width / 2, 1);
                let range = 0..self.width * 64;
                gpu.finish(range.clone()).map_err(failure)?;
                for (dst, &v) in out.as_flattened_mut().iter_mut().zip(gpu.read(range)) {
                    *dst = i64::from(i16::try_from(v as i32).map_err(|_| Response)?);
                }
            } else {
                gpu.finish(0..0).map_err(failure)?;
            }
        }
        Ok(())
    }

    fn range(&self, weights: Radix4Weights<'_>) -> Proof<Box<dyn DigitRange + '_>> {
        range::prepare(
            self,
            weights.linear,
            weights.low,
            weights.tau_lo,
            range::Weights::Dense(weights.high),
            range::Weights::Dense(weights.tau_hi),
        )
    }

    fn range_from_points(
        &self,
        linear: &spliff_verify::pcs::layers::Linear<'_>,
        low: &[E4],
        tau_lo: &[E4],
        tau_point: &[E4],
    ) -> Proof<Box<dyn DigitRange + '_>> {
        range::prepare(
            self,
            linear,
            low,
            tau_lo,
            range::Weights::point(linear.point.get(6..).ok_or(Layout)?)?,
            range::Weights::point(tau_point)?,
        )
    }
}
