//! The bottom three layers are read from signed digits. The first leaf
//! binding is deferred until the next read. All stored levels together
//! use N/4 nodes and share a single arena with N/16 temporary nodes.
use super::*;
use crate::{driver::ContextGuard, CudaAmpereEngine};
use spliff_core::E4;
use spliff_prover::{stage1::RangeTree, ProveError};
use std::sync::MutexGuard;

type Proof<T> = std::result::Result<T, ProveError>;
const NODE: u64 = 64;
const HIST: usize = 32768;
struct Tree<'a> {
    _context: ContextGuard,
    gpu: MutexGuard<'a, Session>,
    digits: DevicePtr,
    counts: DevicePtr,
    levels: DevicePtr,
    first: E4,
    src: DevicePtr,
    start: u32,
    pole: E4,
    size: u32,
    pairs: u32,
    step: u32,
    quad: Function,
    sum: Function,
    bind: Function,
}

impl Drop for Tree<'_> {
    fn drop(&mut self) {
        let len = self.size as usize;
        for (ptr, bytes) in [
            (self.digits, len * 2 + HIST * 4),
            (self.levels, len / 16 * 5 * NODE as usize),
        ] {
            if ptr == 0 {
                continue;
            }
            let stream = self.gpu.compute;
            if let Err(msg) = self.gpu.d.clear(stream, ptr, bytes)
                .and_then(|_| self.gpu.d.sync(stream))
                .and_then(|_| self.gpu.d.free(ptr))
            {
                eprintln!("CUDA range proof could not clear device memory: {msg}");
            }
        }
    }
}

fn failure(msg: String) -> ProveError {
    eprintln!("CUDA range proof failed {msg}");
    ProveError::Layout
}

pub(crate) fn build<'a>(
    engine: &'a CudaAmpereEngine,
    digits: &[i16],
    start: usize,
    counts: &[i64],
    pole: E4,
) -> Proof<Box<dyn RangeTree + 'a>> {
    let len = digits.len();
    if !len.is_power_of_two() || !(HIST..=1 << 26).contains(&len) {
        return Err(ProveError::Unsupported);
    }
    if counts.len() != HIST
        || start > len - HIST
        || start % HIST != 0
        || counts.iter().any(|&x| !(0..=len as i64).contains(&x))
    {
        return Err(ProveError::Layout);
    }
    let gpu = engine.session.lock().map_err(|_| ProveError::Layout)?;
    let mut t = Tree {
        _context: gpu.d.bind().map_err(failure)?,
        quad: gpu.d.function(c"range_quadratic").map_err(failure)?,
        sum: gpu.d.function(c"range_sum").map_err(failure)?,
        bind: gpu.d.function(c"range_bind").map_err(failure)?,
        gpu,
        digits: 0,
        counts: 0,
        levels: 0,
        first: E4::ZERO,
        src: 0,
        start: start as u32,
        pole,
        size: len as u32,
        pairs: 0,
        step: 0,
    };
    // Decline before any work is submitted if VRAM is insufficient.
    let alloc = |_: String| ProveError::Unsupported;
    t.levels = t.gpu.d.alloc(len / 16 * 5 * NODE as usize).map_err(alloc)?;
    t.digits = t.gpu.d.alloc(len * 2 + HIST * 4).map_err(alloc)?;
    t.counts = t.digits + len as u64 * 2;
    t.prepare(digits, counts).map_err(failure)?;
    Ok(Box::new(t))
}

fn decode(src: &[u32]) -> E4 {
    E4(std::array::from_fn(|j| {
        u64::from(src[j * 2]) | u64::from(src[j * 2 + 1]) << 32
    }))
}

impl Tree<'_> {
    fn prepare(&mut self, digits: &[i16], counts: &[i64]) -> Result<()> {
        let gpu = &mut *self.gpu;
        let parents = gpu.d.function(c"range_parents")?;
        gpu.begin()?;
        let h = gpu.queues[0].host;
        for (i, chunk) in digits.chunks(2 * INPUT_WORDS).enumerate() {
            // SAFETY: full pairs of little-endian i16 fit the pinned
            // queue. The transfer finishes before we reuse its storage.
            unsafe {
                h.cast::<i16>()
                    .copy_from_nonoverlapping(chunk.as_ptr(), chunk.len());
                gpu.d.upload(
                    gpu.compute,
                    self.digits + 4 * (i * INPUT_WORDS) as u64,
                    h,
                    chunk.len() / 2,
                )?;
            }
            gpu.d.sync(gpu.compute)?;
        }
        gpu.setup_copy(
            self.counts,
            &counts.iter().map(|&x| x as u32).collect::<Vec<_>>(),
        )?;
        gpu.times.upload_bytes += (digits.len() * 2 + counts.len() * 4) as u64;
        let square = self.pole.mul(self.pole);
        let mut src = 0u64;
        let mut n = self.size / 8;
        while n >= 2 {
            let dst = self.levels + NODE * u64::from(n);
            launch!(gpu,@parents,[n.div_ceil(128),1,1],128,
                src,dst,n,self.digits,self.counts,self.start,self.pole.0,square.0);
            src = dst;
            n /= 2;
        }
        gpu.d.sync(gpu.compute)?;
        gpu.complete();
        Ok(())
    }

    fn reduce(&mut self, low: &[E4], high: &[E4], m: E4, swap: bool) -> Result<[E4; 2]> {
        let n = self.pairs / 2;
        if n == 0
            || low.len().checked_mul(high.len()) != Some(n as usize)
            || low.len() + high.len() > 8192
            || !low.len().is_power_of_two()
            || !high.len().is_power_of_two()
        {
            return Err("invalid range weights".into());
        }
        let gpu = &mut *self.gpu;
        let blocks = n.div_ceil(128).max(high.len() as u32).min(8192);
        let mr = m.mul(self.pole);
        let constant = self.pole.add(self.pole).add(mr.mul(self.pole));
        let slope = E4::ONE.add(mr);
        let (quad, sum) = (self.quad, self.sum);
        gpu.begin()?;
        let words = (low.len() + high.len()) * 8;
        let h = gpu.queues[0].host;
        // SAFETY: E4 has four initialized u64 limbs. The weight bound
        // fits the pinned queue. The preceding read completed, and this
        // upload precedes the result download on the same stream.
        unsafe {
            h.cast::<u64>()
                .copy_from_nonoverlapping(low.as_ptr().cast(), low.len() * 4);
            h.add(low.len() * 8)
                .cast::<u64>()
                .copy_from_nonoverlapping(high.as_ptr().cast(), high.len() * 4);
            gpu.d.upload(gpu.compute, gpu.program, h, words)?;
        }
        gpu.times.upload_bytes += words as u64 * 4;
        launch!(gpu,@quad,[blocks,1,1],128,self.src,gpu.tile,n,
            self.digits,self.counts,self.start,self.pole.0,m.0,u32::from(swap),gpu.program,low.len() as u32,self.step,constant.0,slope.0,self.first.0,self.size / (4 * n));
        launch!(gpu,@sum,[1,1,1],256,gpu.tile,gpu.ring,blocks);
        let v = gpu.read(gpu.ring, 16)?;
        gpu.complete();
        Ok([decode(&v), decode(&v[8..])])
    }

    fn interpolate(&mut self, x: E4) -> Result<()> {
        if self.pairs < 2 || self.src == 0 && self.pairs <= 512 {
            return Err("empty range round".into());
        }
        // The first leaf fold would write N/2 nodes. Keep its challenge
        // instead. The next quadratic and bind read the interpolated leaves.
        if self.step == 1 {
            self.first = x;
            self.step = 2;
            self.pairs /= 2;
            return Ok(());
        }
        let span = self.size / 16;
        let offset = |i| self.levels + NODE * u64::from(i);
        // Before reaching the implicit layers only the prefix below the
        // current layer is dead. Alternate it with the extra N/16 slots.
        let dst = if self.pairs == 4 * span {
            offset(span)
        } else if self.src == self.levels {
            offset(4 * span)
        } else {
            self.levels
        };
        let gpu = &mut *self.gpu;
        let bind = self.bind;
        // A reduction from N/4 to N/8 overlaps its input. The first
        // launch reads [1,3) into [0,1), the second [3,5) into [1,2),
        // in units of N/16. The same stream orders the two launches.
        let batch = if self.src == offset(span) && self.pairs == 2 * span {
            span
        } else {
            self.pairs
        };
        for base in (0..self.pairs).step_by(batch as usize) {
            launch!(gpu,@bind,[batch.div_ceil(128),1,1],128,self.src,dst,self.pairs,
                self.digits,self.counts,self.start,self.pole.0,x.0,self.step,self.first.0,base,self.size / (2 * self.pairs));
        }
        self.src = dst;
        self.pairs /= 2;
        self.step *= 2;
        Ok(())
    }
}

impl RangeTree for Tree<'_> {
    fn layer(&mut self, depth: usize) -> Proof<()> {
        if depth >= self.size.ilog2() as usize {
            return Err(ProveError::Layout);
        }
        self.pairs = 1 << depth;
        let nodes = self.pairs * 2;
        self.step = u32::from(nodes == self.size);
        self.src = if nodes >= self.size / 4 {
            // A null source with step=0 denotes parents or grandparents.
            self.first = self.pole.mul(self.pole);
            0
        } else {
            self.levels + NODE * u64::from(nodes)
        };
        Ok(())
    }
    fn quadratic(&mut self, low: &[E4], high: &[E4], mix: E4, swap: bool) -> Proof<[E4; 2]> {
        self.reduce(low, high, mix, swap).map_err(failure)
    }
    fn bind(&mut self, x: E4) -> Proof<()> {
        self.interpolate(x).map_err(failure)
    }
    fn pairs(&mut self) -> Proof<Vec<[[E4; 2]; 2]>> {
        if self.src == 0 || self.pairs > 512 {
            return Err(ProveError::Layout);
        }
        let words = self
            .gpu
            .read(self.src, self.pairs as usize * 32)
            .map_err(failure)?;
        Ok(words
            .chunks_exact(32)
            .map(|v| {
                [
                    [decode(v), decode(&v[8..])],
                    [decode(&v[16..]), decode(&v[24..])],
                ]
            })
            .collect())
    }
}
