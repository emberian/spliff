//! One proof-local allocation of biased codes and their signed radix-four
//! expansion. The prover owns the transcript and the small output vectors.
use crate::{
    pm60,
    runtime::{Buffer, Job, Kernel, Pool},
};
use rayon::prelude::*;
use spliff_core::E4;
use spliff_prover::{
    stage1::{BlockSpectrum, DigitRange, DigitSource, DigitsHandle, Radix4Weights},
    ProveError,
};
use spliff_verify::pcs::layers::MAX_BLOCKS;

type Proof<T> = Result<T, ProveError>;

struct Digits<'a> {
    job: Job<'a>,
    codes: Buffer,
    bytes: Buffer,
    width: usize,
    narrow: bool,
    live: Vec<bool>,
    // Complete zero blocks share one image. A ragged block always has
    // its own literal zero extension, independent of the logical bias.
    map: Vec<u32>,
    unique: usize,
}

fn words(values: &[E4]) -> &[u32] {
    const _: () = assert!(size_of::<E4>() == 32);
    // SAFETY: E4 consists of four initialized u64s without padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 8) }
}

pub(super) fn prepare<'a>(
    job: Job<'a>,
    source: DigitSource<'_>,
    width: usize,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    if !job.skip_zeros
        || !matches!(width, 1024 | 2048 | 4096 | 8192)
        || !(1..=1 << 24).contains(&source.rings)
        || source.rings > width / 8 * MAX_BLOCKS
    {
        return Err(ProveError::Unsupported);
    }
    let _pool = Pool::new();
    let mut codes = job
        .try_buffer(source.rings * 32)
        .ok_or(ProveError::Unsupported)?;
    let mut live = vec![false; source.rings];
    let bias = if source.narrow { 16384 } else { 32768 };
    let zero = if source.narrow { 0xc000 } else { 0x8000 };
    // Write the checked reader directly into MTLStorageModeShared. The
    // code of zero includes the unsigned top plane on a narrow layer.
    let dst = codes.cleared(codes.len());
    // SAFETY: exactly 128 bytes per ring, u32 alignment suffices for u16.
    let rows = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<[u16; 64]>(), source.rings)
    };
    rows.par_iter_mut()
        .zip(&mut live)
        .enumerate()
        .try_for_each(|(i, (dst, flag))| {
            let row = (source.read)(i);
            if row.iter().any(|x| !(-bias..bias).contains(x)) {
                return Err(ProveError::InvalidRow);
            }
            *flag = row != [0; 64];
            *dst = row.map(|x| (x + zero) as u16);
            Ok(())
        })?;
    let mut ids = Vec::new();
    let mut zero = None;
    let map = live
        .chunks(width / 8)
        .enumerate()
        .map(|(i, group)| {
            let slot = ids.len() as u32;
            if group.len() == width / 8 && !group.contains(&true) {
                if let Some(shared) = zero {
                    return shared;
                }
                zero = Some(slot);
            }
            ids.push(i as u32);
            slot
        })
        .collect();
    let unique = ids.len();
    let bytes = job
        .try_buffer(unique * width * 16)
        .ok_or(ProveError::Unsupported)?;
    let blocks = job.upload(&ids);
    let count = job.upload(&[(source.rings * 64) as u32]);
    let mut cmd = job.commands(&_pool);
    // SAFETY: one output ulong per coefficient. The last block is padded by the shader.
    unsafe {
        cmd.dispatch(
            Kernel::digit_encode,
            &[&codes, &blocks, &bytes, &count],
            [width / 16, unique, 1],
        );
    }
    let ms = cmd.commit().wait();
    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
        eprintln!(
            "metal digit_encode rings={} width={width} unique={unique} gpu_ms={ms:.3}",
            source.rings
        );
    }
    Ok(Box::new(Digits {
        job,
        codes,
        bytes,
        width,
        narrow: source.narrow,
        live,
        map,
        unique,
    }))
}

// SAFETY: T must have u32 alignment or greater and accept every bit
// pattern. The closure must wait for all writes before returning.
unsafe fn output<T>(
    d: &Job<'_>,
    out: &mut [T],
    live: usize,
    stage: &str,
    dispatch: impl FnOnce(&Buffer, &Pool) -> f64,
) -> Proof<()> {
    let n = std::mem::size_of_val(out) / 4;
    let written = std::mem::size_of_val(&out[..live]) / 4;
    let ptr = out.as_mut_ptr().cast::<u32>();
    let shared = d.shared(ptr, n);
    let copy = shared.is_none();
    let dst = match shared {
        Some(b) => b,
        None => d.try_buffer(n).ok_or(ProveError::Unsupported)?,
    };
    // Drain the autorelease pool before relinquishing borrowed storage.
    let ms = dispatch(&dst, &Pool::new());
    if copy {
        ptr.copy_from_nonoverlapping(dst.read(written).as_ptr(), written);
    }
    if std::env::var_os("SPLIFF_METAL_TIMINGS").is_some() {
        eprintln!("metal {stage} shared={} gpu_ms={ms:.3}", !copy);
    }
    Ok(())
}

impl DigitsHandle for Digits<'_> {
    fn download(&self, out: &mut [i8]) -> Proof<()> {
        if out.len() != self.live.len() * 512 {
            return Err(ProveError::Layout);
        }
        let size = self.width * 64;
        // SAFETY: the encoding command has completed and no pass mutates the digits.
        let src = unsafe {
            let raw = self.bytes.read(self.bytes.len());
            std::slice::from_raw_parts(raw.as_ptr().cast::<i8>(), raw.len() * 4)
        };
        for (dst, &i) in out.chunks_mut(size).zip(&self.map) {
            dst.copy_from_slice(&src[i as usize * size..][..dst.len()]);
        }
        Ok(())
    }

    fn blocks(&self, key: &[[u64; 128]]) -> Proof<Vec<BlockSpectrum>> {
        let rows = pm60::resident(&self.job, key, &self.bytes, self.width, self.unique)?;
        if rows.len() == self.map.len() {
            return Ok(rows);
        }
        Ok(self.map.iter().map(|&i| rows[i as usize]).collect())
    }

    fn partials(&self, weights: &[E4]) -> Proof<Vec<[E4; 64]>> {
        if weights.len() != self.width {
            return Err(ProveError::Layout);
        }
        let d = &self.job;
        let _pool = Pool::new();
        let w = words(weights);
        // SAFETY: synchronous read-only access to the weights.
        let weight =
            unsafe { d.shared(w.as_ptr().cast_mut(), w.len()) }.unwrap_or_else(|| d.upload(w));
        let stripes = self.width / 128;
        let sums = d
            .try_buffer(self.unique * stripes * 256 * 4)
            .ok_or(ProveError::Unsupported)?;
        let count = d.upload(&[stripes as u32]);
        let map = d.upload(&self.map);
        let blocks = self.map.len();
        // Eight partial rows fill one 16 KiB page. Only the live rows
        // are returned, including repeated blocks in original order.
        let mut rows = vec![[E4::ZERO; 64]; blocks.next_multiple_of(8)];
        // SAFETY: E4 is four u64s. Each stripe consumes 128 complete rows,
        // then a group per logical block writes exactly 64 E4s.
        unsafe {
            output(d, &mut rows, blocks, "partials", |dst, pool| {
                let mut cmd = d.commands(pool);
                cmd.dispatch(
                    Kernel::digit_partial,
                    &[&self.bytes, &weight, &sums],
                    [stripes, self.unique, 1],
                );
                cmd.dispatch(
                    Kernel::digit_partial_sum,
                    &[&sums, dst, &count, &map],
                    [blocks, 1, 1],
                );
                cmd.commit().wait()
            })?;
        }
        rows.truncate(blocks);
        Ok(rows)
    }

    fn fold(&self, coins: &[[i8; 64]], out: &mut [[i64; 64]]) -> Proof<()> {
        if out.len() != self.width
            || coins.len() != self.map.len()
            || coins.as_flattened().iter().any(|x| x.unsigned_abs() > 2)
        {
            return Err(ProveError::Layout);
        }
        let d = &self.job;
        let _pool = Pool::new();
        let n = self.width * 64;
        let splits = coins.len().div_ceil(32).min(16);
        let mut c = d.buffer(coins.len() * 16);
        // SAFETY: initialize exactly the allocated bytes without assuming coin alignment.
        unsafe {
            c.cleared(c.len())
                .as_mut_ptr()
                .cast::<[i8; 64]>()
                .copy_from_nonoverlapping(coins.as_ptr(), coins.len())
        };
        let packed = d.buffer(coins.len() * 512);
        let count = d.upload(&[coins.len() as u32]);
        let map = d.upload(&self.map);
        let partial = d.try_buffer(n * splits).ok_or(ProveError::Unsupported)?;
        let parts = d.upload(&[splits as u32]);
        let bad = d.upload(&[0]);
        // SAFETY: all widths are multiples of 128 coefficients. Each map entry
        // names a whole padded block. The last pass writes n signed longs.
        unsafe {
            output(d, out, self.width, "fold_digits", |dst, pool| {
                let mut cmd = d.commands(pool);
                cmd.dispatch(Kernel::digit_coins, &[&c, &packed], [coins.len() * 8, 1, 1]);
                cmd.dispatch(
                    Kernel::digit_fold,
                    &[&self.bytes, &packed, &map, &count, &partial],
                    [self.width / 8, splits, 1],
                );
                cmd.dispatch(
                    Kernel::digit_finish,
                    &[&partial, dst, &parts, &bad],
                    [n / 128, 1, 1],
                );
                cmd.commit().wait()
            })?;
            if bad.read(1)[0] != 0 {
                return Err(ProveError::Response);
            }
        }
        Ok(())
    }

    fn range(&self, weights: Radix4Weights<'_>) -> Proof<Box<dyn DigitRange + '_>> {
        range::prepare(self, weights)
    }
}

mod range;
#[cfg(test)]
mod tests;
