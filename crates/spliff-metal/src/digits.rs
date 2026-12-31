//! All resident passes share one proof-local array of 16-bit codes.
//! Each consumer unpacks its signed radix-four digits in registers.
use crate::{
    pm60,
    runtime::{output, Buffer, Job, Kernel, Pool},
};
use rayon::prelude::*;
use spliff_core::E4;
use spliff_prover::{
    stage1::{
        BlockSpectrum, DigitRange, DigitSource, DigitsHandle, Radix4Weights, W0Bind, W0Gram,
        W0Linear,
    },
    ProveError,
};
use spliff_verify::pcs::layers::MAX_BLOCKS;

type Proof<T> = Result<T, ProveError>;

// Packed indices use at most 2^31 coefficient slots. Histogram atomics
// and low-fold pairs include two extra slots for zero and padding.
const MAX_LOGICAL_RINGS: usize = 1 << 25;

struct Digits<'a> {
    job: Job<'a>,
    codes: Buffer,
    ids: Buffer,
    width: usize,
    narrow: bool,
    live: Vec<bool>,
    // Complete zero blocks share one image. A ragged block always has
    // its own literal zero extension, independent of the logical bias.
    map: Vec<usize>,
}

fn words(values: &[E4]) -> &[u32] {
    const _: () = assert!(size_of::<E4>() == 32);
    // SAFETY: E4 consists of four initialized u64s without padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), values.len() * 8) }
}

// SAFETY: caller has waited for the last GPU writer. Every field element
// consists of four u64s in the same order as the Metal struct.
unsafe fn fields(buf: &Buffer, count: usize) -> &[E4] {
    let ptr = buf.read(8 * count).as_ptr().cast::<E4>();
    assert!(ptr.is_aligned());
    std::slice::from_raw_parts(ptr, count)
}

pub(super) fn prepare<'a>(
    job: Job<'a>,
    source: DigitSource<'_>,
    width: usize,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    let _pool = Pool::new();
    let mut codes = allocate(&job, source, width)?;
    let mut live = vec![false; source.rings];
    fill_host(source, &mut codes, &mut live, 0)?;
    encode(job, source, width, codes, live)
}

fn allocate(job: &Job<'_>, source: DigitSource<'_>, width: usize) -> Proof<Buffer> {
    if !job.skip_zeros
        || !matches!(width, 1024 | 2048 | 4096 | 8192)
        || !(1..=MAX_LOGICAL_RINGS).contains(&source.rings)
        || source.rings > width / 8 * MAX_BLOCKS
    {
        return Err(ProveError::Unsupported);
    }
    // Missing coefficients in the final block are eight literal zero
    // digits (0xaaaa), distinct from either representation of logical zero.
    let words = source.rings.next_multiple_of(width / 8) * 32;
    let mut codes = job.try_buffer(words).ok_or(ProveError::Unsupported)?;
    let end = source.rings * 32;
    codes.cleared_range(end, words - end).fill(0xaaaa_aaaa);
    Ok(codes)
}

fn fill_host(
    source: DigitSource<'_>,
    codes: &mut Buffer,
    live: &mut [bool],
    first: usize,
) -> Proof<()> {
    let bias = if source.narrow { 16384 } else { 32768 };
    let zero = if source.narrow { 0xc000 } else { 0x8000 };
    // Write the checked reader directly into MTLStorageModeShared. The
    // code of zero includes the unsigned top plane on a narrow layer.
    let dst = codes.cleared_range(first * 32, live.len() * 32);
    // SAFETY: exactly 128 bytes per ring, u32 alignment suffices for u16.
    let rows =
        unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<[u16; 64]>(), live.len()) };
    rows.par_iter_mut()
        .zip(live)
        .enumerate()
        .try_for_each(|(i, (dst, flag))| {
            let row = (source.read)(first + i);
            if row.iter().any(|x| !(-bias..bias).contains(x)) {
                return Err(ProveError::InvalidRow);
            }
            *flag = row != [0; 64];
            *dst = row.map(|x| (x + zero) as u16);
            Ok(())
        })
}

fn encode<'a>(
    job: Job<'a>,
    source: DigitSource<'_>,
    width: usize,
    codes: Buffer,
    live: Vec<bool>,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    let _pool = Pool::new();
    let mut ids = Vec::new();
    let mut zero = None;
    let map = live
        .chunks(width / 8)
        .enumerate()
        .map(|(i, group)| {
            let slot = ids.len();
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
    let ids = job.upload(&ids);
    Ok(Box::new(Digits {
        job,
        codes,
        ids,
        width,
        narrow: source.narrow,
        live,
        map,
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
            return Err(ProveError::Layout);
        }
        // SAFETY: the caller's ordered codes are immutable, and any
        // retained W0 source has completed its encoding command.
        let codes = unsafe { self.codes.read(self.live.len() * 32) };
        out.par_chunks_exact_mut(16)
            .zip(codes.par_iter())
            .for_each(|(dst, &word)| {
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = ((word >> (2 * i)) & 3) as i8 - 2;
                }
            });
        Ok(())
    }

    fn blocks(&self, key: &[[u64; 128]]) -> Proof<Vec<BlockSpectrum>> {
        let (rows, map) = self.indexed_blocks(key)?;
        Ok(match map {
            Some(ids) => ids.iter().map(|&i| rows[i]).collect(),
            None => rows,
        })
    }

    fn indexed_blocks(&self, key: &[[u64; 128]]) -> Proof<(Vec<BlockSpectrum>, Option<&[usize]>)> {
        let rows = pm60::resident(&self.job, key, &self.codes, self.width, &self.ids)?;
        let map = (rows.len() != self.map.len()).then_some(self.map.as_slice());
        Ok((rows, map))
    }

    fn upper_blocks(&self, key: &[[u64; 128]], rings: &[[i32; 64]]) -> Proof<Vec<BlockSpectrum>> {
        pm60::upper(&self.job, key, rings)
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
            .try_buffer(self.ids.len() * stripes * 256 * 4)
            .ok_or(ProveError::Unsupported)?;
        let count = d.upload(&[stripes as u32]);
        let map = d.upload(&self.map.iter().map(|&i| i as u32).collect::<Vec<_>>());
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
                    &[&self.codes, &weight, &sums, &self.ids],
                    [stripes, self.ids.len(), 1],
                );
                cmd.dispatch(
                    Kernel::digit_partial_sum,
                    &[&sums, dst, &count, &map],
                    [blocks, 1, 1],
                );
                Ok(cmd.commit().wait())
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
                    &[&self.codes, &packed, &count, &partial],
                    [self.width / 8, splits, 1],
                );
                cmd.dispatch(
                    Kernel::digit_finish,
                    &[&partial, dst, &parts, &bad],
                    [n / 128, 1, 1],
                );
                Ok(cmd.commit().wait())
            })?;
            if bad.read(1)[0] != 0 {
                return Err(ProveError::Response);
            }
        }
        Ok(())
    }

    fn range(&self, weights: Radix4Weights<'_>) -> Proof<Box<dyn DigitRange + '_>> {
        range::prepare(self, weights, None)
    }

    fn range_from_points(
        &self,
        linear: &spliff_verify::pcs::layers::Linear<'_>,
        low: &[E4],
        tau_lo: &[E4],
        tau_point: &[E4],
    ) -> Proof<Box<dyn DigitRange + '_>> {
        range::from_points(self, linear, low, tau_lo, tau_point)
    }
}

mod range;
mod stage2;
mod w0;
pub(super) use w0::Cache;
pub(super) use range::radix4_tail;
#[cfg(test)]
mod tests;
