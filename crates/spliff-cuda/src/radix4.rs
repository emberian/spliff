//! Resident non-leaf radix-four sumchecks. Keep the transcript on the
//! host. Only six field elements cross the link per challenge.
use super::*;
use spliff_core::E4;
use spliff_prover::stage1::{Radix4Bind, Radix4Tail};

#[repr(C)]
struct Input {
    params: DevicePtr,
    digits: DevicePtr,
    high: DevicePtr,
    tau: DevicePtr,
    data: u32,
    padded: u32,
    pads: u32,
    pitch: u32,
}

const BYTES: usize = size_of::<E4>();
const _: () = assert!(BYTES == 32 && size_of::<Input>() == 48);

// digit_fold addresses 16 u32 words per digit ring and eight digit rings
// per logical ring. The last word at this limit is exactly u32::MAX.
const MAX_LOGICAL_RINGS: usize = 1 << 25;
const _: () = assert!(MAX_LOGICAL_RINGS as u64 * 8 * 16 == 1u64 << 32);

fn limbs(values: &[E4]) -> &[u64] {
    // SAFETY: E4 is repr(C), four u64s with no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), 4 * values.len()) }
}

fn element(words: &[u32]) -> E4 {
    E4(std::array::from_fn(|i| {
        u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32)
    }))
}

pub(crate) fn blocks(
    engine: &CudaAmpereEngine,
    key: &[[u64; 128]],
    digits: &[i8],
    privacy: PrivacyMode,
) -> Proof<Vec<spliff_prover::stage1::BlockSpectrum>> {
    const BLOCK: usize = spliff_verify::pcs::PCS_BLOCK * 64;
    let n = digits.len().div_ceil(BLOCK);
    if !(1..=spliff_verify::pcs::layers::MAX_BLOCKS).contains(&n)
        || !digits.len().is_multiple_of(64)
    {
        return Err(ProveError::Unsupported);
    }
    let mut gpu = engine.session.lock().map_err(|_| ProveError::Layout)?;
    let _ctx = gpu.d.bind().map_err(failure)?;
    gpu.touch(privacy);
    let prior = std::mem::take(&mut gpu.times);
    let mut out = Vec::with_capacity(n);
    let result = digits
        .chunks(64 * BLOCK)
        .enumerate()
        .try_for_each(|(i, d)| {
            tree_stripe(
                &mut gpu,
                privacy,
                (i == 0).then_some(key),
                Stripe::Byte(d),
                &mut out,
            )
        });
    gpu.finish_phase("blocks", prior);
    gpu.scrub().map_err(failure)?;
    result.map_err(failure)?;
    Ok(out)
}

pub(crate) fn run(
    engine: &CudaAmpereEngine,
    input: &Radix4Tail<'_>,
    bind: &mut Radix4Bind<'_>,
) -> Proof<E4> {
    let linear = input.linear;
    let rings = input.tau_hi.len();
    if !rings.is_power_of_two()
        || !(2048..=1 << 21).contains(&rings)
        || input.low.len() != 64
        || input.tau_lo.len() != 64
        || linear.shape.data > input.high.len()
        || input.high.len() > rings
        || linear.pads.len() > 64
        || input.digits.len() > rings * 512
        || !input.digits.len().is_multiple_of(512)
    {
        return Err(ProveError::Unsupported);
    }
    let n = rings * 64;
    let mut gpu = engine.session.lock().map_err(|_| ProveError::Layout)?;
    let _ctx = gpu.d.bind().map_err(failure)?;
    // The first bind stores only half the rows. Reserve everything
    // before the first callback so allocation failure can use the CPU.
    let params_len = 256 + 18 + 128 + 1 + linear.pads.len() * 64;
    let params_bytes = BYTES * (params_len + input.high.len() + rings);
    let packed_bytes = input.digits.len() / 4;
    let bytes = params_bytes + packed_bytes + (n / 2) * 3 * BYTES;
    let ptr = gpu.d.alloc(bytes).map_err(|_| ProveError::Unsupported)?;
    let digits = ptr + params_bytes as u64;
    let rows = digits + packed_bytes as u64;
    let args = Input {
        params: ptr,
        digits,
        high: ptr + (params_len * BYTES) as u64,
        tau: ptr + ((params_len + input.high.len()) * BYTES) as u64,
        data: linear.shape.data as u32,
        padded: (input.digits.len() / 8) as u32,
        pads: linear.pads.len() as u32,
        pitch: 0,
    };
    let compute = |gpu: &mut Session, bind: &mut Radix4Bind<'_>| -> Result<E4> {
        let third = gpu.d.function(c"range_third")?;
        let grid = gpu.d.function(c"range_grid")?;
        let fold = gpu.d.function(c"range_bind")?;
        let reduce = gpu.d.function(c"range_reduce")?;
        gpu.begin()?;
        gpu.stage_u64s(
            ptr,
            [
                limbs(&input.table),
                limbs(input.factors.as_flattened()),
                limbs(input.low),
                limbs(input.tau_lo),
                &linear.scale.0,
                limbs(linear.pads.as_flattened()),
                limbs(input.high),
                limbs(input.tau_hi),
            ],
        )?;
        gpu.stage_radix4(digits, input.digits)?;
        let n = n as u32;
        let mut size = n;
        let mut stride = 0u32;
        let mut fixed = [E4::ZERO; 5];
        loop {
            let blocks = size.div_ceil(128).min(4096);
            if size == n {
                gpu.start_interval("range_third")?;
                launch!(gpu,@third,[blocks,6,1],128,args,n,gpu.tile);
            } else {
                gpu.start_interval("range_grid")?;
                launch!(gpu,@grid,[blocks,6,1],128,args,gpu.program,rows,stride,size,gpu.tile);
            }
            gpu.end_interval()?;
            gpu.start_interval("range_reduce")?;
            launch!(gpu,@reduce,[1,6,1],128,gpu.tile,blocks,gpu.ring);
            gpu.end_interval()?;
            let words = gpu.read(gpu.ring, 6 * 8)?;
            let values = std::array::from_fn(|i| element(&words[i * 8..]));
            let Some(next) = bind(values) else {
                gpu.complete();
                return Err("range sumcheck rejected".into());
            };
            if size == n {
                fixed[..4].copy_from_slice(&next);
            } else {
                fixed[4] = next[0];
            }
            gpu.stage_u64s(gpu.program, [limbs(&fixed)])?;
            if size != n {
                gpu.start_interval("range_bind")?;
                launch!(gpu,@fold,[size.div_ceil(128),1,1],128,args,gpu.program,rows,stride,size);
                gpu.end_interval()?;
                stride = (2 * stride).max(1);
            }
            if size == 1 {
                // Row is [linear, digit, equality].
                let w = element(gpu.read(rows + BYTES as u64, 8)?);
                gpu.complete();
                return Ok(w);
            }
            size /= 2;
        }
    };
    let prior = std::mem::take(&mut gpu.times);
    let result = compute(&mut gpu, bind);
    gpu.finish_phase("range", prior);
    let retired = gpu.retire_buffers(&[ptr]);
    let scrub = gpu.scrub();
    retired.and(scrub).map_err(failure)?;
    result.map_err(failure)
}

#[path = "digit_range.rs"]
mod digit_range;
use spliff_prover::stage1::{BlockSpectrum, DigitRange, DigitsHandle, Radix4Weights};

// Acquire the session per pass. Host work between passes can use Rayon.
// Device storage stays registered with its original session until Drop.
struct Allocation<'a> {
    engine: &'a CudaAmpereEngine,
    ptr: DevicePtr,
}

impl<'a> Allocation<'a> {
    fn new(engine: &'a CudaAmpereEngine, bytes: usize) -> Proof<Self> {
        let mut gpu = engine.session.lock().map_err(|_| ProveError::Layout)?;
        let _ctx = gpu.d.bind().map_err(failure)?;
        let ptr = gpu.d.alloc(bytes).map_err(|_| ProveError::Unsupported)?;
        Ok(Self { engine, ptr })
    }

    fn phase<T>(&self, phase: &str, run: impl FnOnce(&mut Session) -> Result<T>) -> Proof<T> {
        let mut gpu = self.engine.session.lock().map_err(|_| ProveError::Layout)?;
        let _ctx = gpu.d.bind().map_err(failure)?;
        let prior = std::mem::take(&mut gpu.times);
        let result = run(&mut gpu);
        gpu.finish_phase(phase, prior);
        result.map_err(failure)
    }
}

impl Drop for Allocation<'_> {
    fn drop(&mut self) {
        let mut gpu = self
            .engine
            .session
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cleanup = gpu
            .d
            .bind()
            .and_then(|_ctx| gpu.retire_buffers(&[self.ptr]));
        if let Err(msg) = cleanup {
            gpu.retire_session();
            eprintln!("CUDA digit cleanup failed: {msg}");
        }
    }
}

struct Digits<'a> {
    narrow: bool,
    storage: Allocation<'a>,
    width: usize,
    rings: usize,
    // Only whole blocks with identical logical zero input share an image.
    blocks: Vec<u32>,
    positions: Vec<usize>,
}

/// Reuse the checked shorts bound to the source trees. Upload the
/// much smaller remaining intervals together.
pub(super) fn cached<'a>(
    engine: &'a CudaAmpereEngine,
    source: spliff_prover::stage1::DigitSource<'_>,
    width: usize,
    fl: &FoldedLayout,
    c: DevicePtr,
    z: DevicePtr,
    yg: Option<DevicePtr>,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    if !source.narrow
        || !matches!(width, 1024 | 2048 | 4096 | 8192)
        || source.rings < fl.w0_total
        || source.rings > MAX_LOGICAL_RINGS
        || source.rings > width / 8 * spliff_verify::pcs::layers::MAX_BLOCKS
        || fl.w0_c_levels.first().map(|v| v.1) != Some(fl.c_total)
        || fl.w0_z_levels.first().map(|v| v.1) != Some(fl.z_total)
        || (yg.is_some() && fl.w0_ygz_levels.first().map(|v| v.1) != Some(fl.ygz_total))
    {
        return Err(ProveError::Unsupported);
    }
    let mut host = Vec::new();
    for levels in [
        &fl.w0_c_levels[1..],
        &fl.w0_ygz_levels[usize::from(yg.is_some())..],
        &fl.w0_z_levels[1..],
    ] {
        host.extend(levels.iter().map(|(seg, len, _, _)| (seg.offset, *len)));
    }
    for seg in [fl.w0_c_ulo, fl.w0_ygz_ulo, fl.w0_z_ulo] {
        host.push((seg.offset, seg.len));
    }
    host.push((fl.w0_total, source.rings - fl.w0_total));
    let rows = source.gather(&host)?;
    let staging = Allocation::new(engine, rows.len() * 128)?;
    let storage = Allocation::new(engine, source.rings * 512)?;
    let mut spans = vec![
        (fl.w0_c_levels[0].0.offset, fl.c_total, c),
        (fl.w0_z_levels[0].0.offset, fl.z_total, z),
    ];
    if let Some(yg) = yg {
        spans.push((fl.w0_ygz_levels[0].0.offset, fl.ygz_total, yg));
    }
    let mut ptr = staging.ptr;
    for (start, len) in host {
        spans.push((start, len, ptr));
        ptr += (len * 128) as u64;
    }
    spans.sort_unstable_by_key(|x| x.0);
    let rings = source.rings * 8;
    let count = rings.div_ceil(width);
    let flags = storage.phase("w0_digits", |gpu| {
        let encode = gpu.d.function(c"w0_encode")?;
        gpu.begin()?;
        gpu.d.clear(gpu.compute, gpu.program, count * 4)?;
        gpu.stage_digits(staging.ptr, rows.as_flattened())?;
        gpu.start_interval("w0_encode")?;
        let shift = (width * 8).ilog2();
        let mut end = 0;
        for (start, len, src) in spans {
            if start < end || start > source.rings || len > source.rings - start {
                return Err("invalid W0 intervals".into());
            }
            for (first, size, p) in [(end, start - end, 0u64), (start, len, src)] {
                if size == 0 {
                    continue;
                }
                let n = (size * 64) as u32;
                launch!(gpu,@encode,[n.div_ceil(256),1,1],256,p,storage.ptr,
                        (first*64) as u32,n,shift,gpu.program);
            }
            end = start + len;
        }
        gpu.end_interval()?;
        let flags = gpu.read(gpu.program, count)?.to_vec();
        gpu.complete();
        Ok(flags)
    })?;
    let mut blocks = Vec::with_capacity(count);
    let mut positions = Vec::with_capacity(count);
    let mut zero = None;
    for (i, live) in flags.into_iter().enumerate() {
        if live > 1 {
            return Err(ProveError::InvalidRow);
        }
        let mut idx = blocks.len();
        if live == 0 && (i + 1) * width <= rings {
            idx = *zero.get_or_insert(idx);
        }
        if idx == blocks.len() {
            blocks.push(i as u32);
        }
        positions.push(idx);
    }
    Ok(Box::new(Digits {
        narrow: true,
        storage,
        width,
        rings,
        blocks,
        positions,
    }))
}

pub(crate) fn upload<'a>(
    engine: &'a CudaAmpereEngine,
    source: spliff_prover::stage1::DigitSource<'_>,
    width: usize,
    privacy: PrivacyMode,
) -> Proof<Box<dyn DigitsHandle + 'a>> {
    if privacy != PrivacyMode::ZkStructuralZeroSkip
        || !matches!(width, 1024 | 2048 | 4096 | 8192)
        || source.rings == 0
        || source.rings > MAX_LOGICAL_RINGS
        || source.rings > width / 8 * spliff_verify::pcs::layers::MAX_BLOCKS
    {
        return Err(ProveError::Unsupported);
    }
    let rings = source.rings * 8;
    let storage = Allocation::new(engine, rings * 64)?;
    let mut blocks = Vec::with_capacity(rings.div_ceil(width));
    let mut positions = Vec::with_capacity(rings.div_ceil(width));
    let mut zero = None;
    // A whole number of blocks per page preserves the global zero map.
    // No Rayon worker holds the CUDA session while reading W0.
    source.stripes((RING_BYTES / 128).min(65536), |first, page| {
        for rows in page.chunks(width / 8) {
            let mut idx = blocks.len();
            if rows.len() == width / 8 && rows.iter().all(|r| *r == [0; 64]) {
                idx = *zero.get_or_insert(idx);
            }
            if idx == blocks.len() {
                blocks.push(positions.len() as u32);
            }
            positions.push(idx);
        }
        storage.phase("digits", |gpu| {
            let encode = gpu.d.function(c"digit_encode")?;
            gpu.begin()?;
            gpu.stage_digits(gpu.ring, page.as_flattened())?;
            let dest = storage.ptr + (first * 512) as u64;
            let n = (page.len() * 64) as u32;
            let narrow = u32::from(source.narrow);
            gpu.start_interval("digit_encode")?;
            launch!(gpu,@encode,[n.div_ceil(256),1,1],256,gpu.ring,dest,n,narrow);
            gpu.end_interval()?;
            gpu.times.stream_syncs += 1;
            gpu.d.sync(gpu.compute)?;
            gpu.collect_intervals()?;
            gpu.complete();
            Ok(())
        })
    })?;
    Ok(Box::new(Digits {
        narrow: source.narrow,
        storage,
        width,
        rings,
        blocks,
        positions,
    }))
}

#[path = "stage2.rs"]
mod stage2;
use spliff_prover::stage1::{W0Bind, W0Gram, W0Linear, W0Z};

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

    fn upper_blocks(&self, key: &[[u64; 128]], rings: &[[i32; 64]]) -> Proof<Vec<BlockSpectrum>> {
        const WIDTH: usize = spliff_verify::pcs::PCS_BLOCK;
        if rings.is_empty() || !rings.len().is_multiple_of(WIDTH) || key.len() != S1_RANK * WIDTH {
            return Err(ProveError::Unsupported);
        }
        let mut out = Vec::with_capacity(rings.len() / WIDTH);
        self.storage.phase("upper", |gpu| {
            for (i, page) in rings.chunks(64 * WIDTH).enumerate() {
                tree_stripe(
                    gpu,
                    PrivacyMode::ZkStructuralZeroSkip,
                    (i == 0).then_some(key),
                    Stripe::Upper(page),
                    &mut out,
                )?;
            }
            Ok(out)
        })
    }

    fn download(&self, out: &mut [i8]) -> Proof<()> {
        if out.len() != self.rings * 64 {
            return Err(ProveError::Layout);
        }
        self.storage.phase("digit_fallback", |gpu| {
            gpu.begin()?;
            for (i, chunk) in out.chunks_mut(RING_BYTES).enumerate() {
                let words =
                    gpu.read(self.storage.ptr + (i * RING_BYTES) as u64, chunk.len() / 4)?;
                for (dst, &word) in chunk.chunks_exact_mut(4).zip(words) {
                    dst.copy_from_slice(&word.to_le_bytes().map(|b| b as i8));
                }
            }
            gpu.complete();
            Ok(())
        })
    }

    fn blocks(&self, key: &[[u64; 128]]) -> Proof<Vec<BlockSpectrum>> {
        let (rows, map) = self.indexed_blocks(key)?;
        Ok(match map {
            None => rows,
            Some(ids) => ids.iter().map(|&i| rows[i]).collect(),
        })
    }

    fn indexed_blocks(&self, key: &[[u64; 128]]) -> Proof<(Vec<BlockSpectrum>, Option<&[usize]>)> {
        const PAGE: usize = RING_BYTES / (4 * TREE_WORDS);
        let stride = key.len() / S1_RANK;
        if key.len() != stride * S1_RANK
            || !matches!(stride, 2048 | 4096 | 8192)
            || stride < self.width
        {
            return Err(ProveError::Unsupported);
        }
        let splits = self.width / TREE_COLUMNS;
        let stripe = PLAN_WORDS / (splits * TREE_WORDS);
        let key_bytes = std::mem::size_of_val(key) + std::mem::size_of_val(&TREE_ROOTS);
        let bytes = key_bytes + self.blocks.len() * 4;
        let extra = (bytes > PROJECTION_BYTES)
            .then(|| Allocation::new(self.storage.engine, bytes))
            .transpose()?;
        let unique = self.storage.phase("blocks", |gpu| {
            let dot = gpu.d.function(c"digit_tree")?;
            let join = gpu.d.function(c"digit_join")?;
            let key_ptr = extra.as_ref().map_or(gpu.projection, |a| a.ptr);
            let ids = key_ptr + key_bytes as u64;
            let mut out = Vec::with_capacity(self.blocks.len());
            gpu.begin()?;
            gpu.stage_bulk(
                key_ptr,
                &[
                    Session::as_words(key.as_flattened()),
                    Session::as_words(TREE_ROOTS.as_flattened()),
                    &self.blocks,
                ],
            )?;
            gpu.times.upload_bytes += bytes as u64;
            let splits = splits as u32;
            for (page, ids_host) in self.blocks.chunks(PAGE).enumerate() {
                for first in (0..ids_host.len()).step_by(stripe) {
                    let n = (ids_host.len() - first).min(stripe) as u32;
                    let map = ids + ((page * PAGE + first) * 4) as u64;
                    let dst = gpu.ring + (first * TREE_WORDS * 4) as u64;
                    gpu.start_interval("splf_tree_dot")?;
                    launch!(gpu,@dot,[n,splits,1],128,self.storage.ptr,key_ptr,gpu.program,
                        self.rings as u32,self.width as u32,stride as u32,map);
                    launch!(gpu,@join,[n,S1_RANK as u32,1],128,gpu.program,dst,splits);
                    gpu.end_interval()?;
                }
                // No readback barriers between stripes of this page.
                out.extend(spectra(gpu.read(gpu.ring, ids_host.len() * TREE_WORDS)?));
            }
            gpu.complete();
            Ok(out)
        })?;
        let map = (self.positions.len() != unique.len()).then_some(self.positions.as_slice());
        Ok((unique, map))
    }

    fn partials(&self, weights: &[E4]) -> Proof<Vec<[E4; 64]>> {
        if weights.len() != self.width {
            return Err(ProveError::Layout);
        }
        self.storage.phase("partials", |gpu| {
            let partial = gpu.d.function(c"digit_partial")?;
            let n = self.rings.div_ceil(self.width);
            let width = self.width as u32;
            let mut out = Vec::with_capacity(n);
            gpu.begin()?;
            gpu.stage_u64s(gpu.program, [limbs(weights)])?;
            let chunk = RING_BYTES / (64 * BYTES);
            for i in (0..n).step_by(chunk) {
                let count = chunk.min(n - i);
                let ptr = self.storage.ptr + (i * self.width * 64) as u64;
                let rings = (self.rings - i * self.width) as u32;
                gpu.start_interval("digit_partial")?;
                launch!(gpu,@partial,[count as u32,1,1],256,ptr,gpu.program,gpu.ring,rings,width);
                gpu.end_interval()?;
                for row in gpu.read(gpu.ring, count * 512)?.chunks_exact(512) {
                    out.push(std::array::from_fn(|k| element(&row[k * 8..])));
                }
            }
            gpu.complete();
            Ok(out)
        })
    }

    fn fold(&self, coins: &[[i8; 64]], out: &mut [[i64; 64]]) -> Proof<()> {
        if out.len() != self.width
            || coins.len() != self.rings.div_ceil(self.width)
            || coins.as_flattened().iter().any(|x| x.unsigned_abs() > 2)
        {
            return Err(ProveError::Layout);
        }
        let overflow = self.storage.phase("fold_digits", |gpu| {
            let prepare = gpu.d.function(c"digit_coins")?;
            let fold = gpu.d.function(c"digit_fold")?;
            let finish = gpu.d.function(c"digit_finish")?;
            let rings = self.rings as u32;
            let width = self.width as u32;
            let n = width * 64;
            let blocks = coins.len() as u32;
            let splits = blocks.div_ceil(32).min(RING_BYTES as u32 / (4 * n));
            gpu.begin()?;
            gpu.stage_bytes(gpu.program, coins.as_flattened())?;
            gpu.d.clear(gpu.compute, gpu.invalid, 4)?;
            gpu.start_interval("digit_fold")?;
            launch!(gpu,@prepare,[blocks.div_ceil(2),1,1],256,gpu.program,gpu.projection,blocks);
            launch!(gpu,@fold,[width/16,splits,1],256,self.storage.ptr,gpu.projection,gpu.ring,rings,width,blocks);
            launch!(gpu,@finish,[n/256,1,1],256,gpu.ring,gpu.program,n,splits,gpu.invalid);
            gpu.end_interval()?;
            let [flag, words] = gpu.read_many([(gpu.invalid, 1), (gpu.program, n as usize / 2)])?;
            let overflow = flag[0] != 0;
            for (pair, w) in out.as_flattened_mut().chunks_exact_mut(2).zip(words) {
                pair[0] = i64::from(*w as i16);
                pair[1] = i64::from((w >> 16) as i16);
            }
            gpu.complete();
            Ok(overflow)
        })?;
        if overflow {
            Err(ProveError::Response)
        } else {
            Ok(())
        }
    }

    fn range(&self, weights: Radix4Weights<'_>) -> Proof<Box<dyn DigitRange + '_>> {
        digit_range::prepare(self, weights, None)
    }

    fn range_from_points(
        &self,
        linear: &spliff_verify::pcs::layers::Linear<'_>,
        low: &[E4],
        tau_lo: &[E4],
        tau_point: &[E4],
    ) -> Proof<Box<dyn DigitRange + '_>> {
        digit_range::from_points(self, linear, low, tau_lo, tau_point)
    }
}
