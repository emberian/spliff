//! Proof-local, signed radix-four digits. Shards begin on whole logical
//! blocks, so every pass uses the same addresses, including the ragged end.
use crate::{
    device::{self, Lease, Storage, ARENA_WORDS},
    radix4,
    resident::{failure, Proof},
    w0, VulkanRdnaEngine,
};
use spliff_core::{PrivacyMode, E4};
use spliff_prover::{
    stage1::{BlockSpectrum, DigitRange, DigitSource, DigitsHandle, Radix4Weights, S1_RANK},
    ProveError::{Layout, Response, Unsupported},
};
use spliff_verify::pcs::layers::MAX_BLOCKS;

mod range;

const MODE: PrivacyMode = PrivacyMode::ZkStructuralZeroSkip;
const PRODUCT: u32 = S1_RANK as u32 * 256;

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
    width: u32,
    narrow: bool,
    capacity: usize,
    live: Vec<bool>,
}

pub(super) fn upload<'a>(
    engine: &'a VulkanRdnaEngine,
    source: DigitSource<'_>,
    width: usize,
    privacy: PrivacyMode,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    if privacy != MODE
        || !matches!(width, 1024 | 2048 | 4096 | 8192)
        || !(1..=1 << 24).contains(&source.rings)
        || source.rings > width / 8 * MAX_BLOCKS
    {
        return Err(Unsupported);
    }
    // Leave space for the larger range workspace even on devices with
    // small maxStorageBufferRange. Each logical ring has eight digit rings.
    let (capacity, storage) = {
        let gpu = Lease::new(&engine.gpu, MODE).map_err(failure)?;
        if !gpu.int64 {
            return Err(Unsupported);
        }
        let mut capacity = 1 << 20;
        while (capacity * 36 + 68) * 32 > gpu.storage_limit() {
            capacity /= 2;
        }
        let storage = (0..source.rings)
            .step_by(capacity)
            .map(|i| {
                gpu.alloc((source.rings - i).min(capacity) * 128)
                    .map_err(|_| Unsupported)
            })
            .collect::<Proof<Vec<_>>>()?;
        (capacity, storage)
    };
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
        let mut ids = Vec::new();
        let mut zero = None;
        let map = live[first..]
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
                ],
                chunk.len().div_ceil(2) as u32,
                1,
            );
            gpu.finish(0..0).map_err(failure)?;
        }
        shards.push(Shard {
            bytes,
            rings: rows.len() as u32 * 8,
            ids,
            map,
        });
        Ok(())
    })?;
    Ok(Box::new(Digits {
        engine,
        shards,
        width: width as u32,
        narrow: source.narrow,
        capacity,
        live,
    }))
}

impl DigitsHandle for Digits<'_> {
    fn download(&self, out: &mut [i8]) -> Proof<()> {
        if out.len() != self.live.len() * 512 {
            return Err(Layout);
        }
        let mut gpu = Lease::new(&self.engine.gpu, MODE).map_err(failure)?;
        for (shard, dst) in self.shards.iter().zip(out.chunks_mut(self.capacity * 512)) {
            for (i, chunk) in dst.chunks_mut(ARENA_WORDS as usize * 4).enumerate() {
                let start = i as u32 * ARENA_WORDS;
                let n = (chunk.len() / 4) as u32;
                gpu.begin(0..0, 0..0).map_err(failure)?;
                gpu.stamp(1);
                gpu.load(&shard.bytes, start..start + n, 0);
                gpu.finish(0..n).map_err(failure)?;
                for (d, w) in chunk.chunks_exact_mut(4).zip(gpu.read(0..n)) {
                    d.copy_from_slice(&w.to_le_bytes().map(|x| x as i8));
                }
            }
        }
        Ok(())
    }

    fn blocks(&self, key: &[[u64; 128]]) -> Proof<Vec<BlockSpectrum>> {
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
        let mut result = Vec::new();
        for (j, shard) in self.shards.iter().enumerate() {
            gpu.bind_aux(Some(&shard.bytes));
            gpu.upload(ids, &shard.ids);
            let mut unique = Vec::with_capacity(shard.ids.len());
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
                        &[spec, partial, self.width, stride as u32, S1_RANK as u32, flags],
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
                unique.extend(w0::spectra(gpu.read(range)));
            }
            result.extend(shard.map.iter().map(|&i| unique[i]));
        }
        Ok(result)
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
        range::prepare(self, weights)
    }
}
