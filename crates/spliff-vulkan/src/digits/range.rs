//! Contract logical zeros and literal padding separately until all six
//! coefficient variables have been bound. Restore the original ring order
//! for the high variables, sharing the ordinary radix-four grid and bind.
use super::*;
use crate::device::Gpu;
use spliff_prover::{stage1::Radix4Bind, ProveError::Sumcheck};

// Word offsets corresponding to radix4.glsl and digits.glsl.
const LOW: u32 = 279 * 8;
const OUT: u32 = 98304 * 8;
const BINS: u32 = 100000 * 8;
const BIN_WORDS: u32 = 65536 * 16;
const HIST: u32 = 2097152;
const SRC: u32 = 1048576 * 8;
const _: () =
    assert!(OUT + 512 * 16 <= BINS && BINS + BIN_WORDS <= HIST && HIST + 98304 * 24 <= SRC);

struct Work<'a> {
    rows: Storage<'a>,
    digits: Option<&'a Storage<'a>>,
    n: u32,
    active: u32,
    base: u32,
    data: u32,
    pads: u32,
    zero: u32,
}

impl Work<'_> {
    fn select(&self, gpu: &Gpu) {
        gpu.bind_aux(Some(&self.rows));
        gpu.bind_digits(self.digits);
    }

    fn params(&self, step: u32, count: u32) -> [u32; 9] {
        [
            self.n, step, count, 0, 0, self.data, self.pads, self.base, self.zero,
        ]
    }

    fn bind(&self, gpu: &Gpu, width: u32, count: u32, low: bool) {
        let mut p = self.params(width, count);
        p[3] = low as u32;
        let groups = count.div_ceil(128);
        // Flatten a two-dimensional dispatch for large first rounds.
        let y = groups.div_ceil(65535);
        gpu.dispatch(device::DIGIT_BIND, &p, groups.div_ceil(y), y);
        gpu.barrier();
    }
}

struct Range<'a> {
    engine: &'a VulkanRdnaEngine,
    shards: Vec<Work<'a>>,
    params: Vec<E4>,
    bins: Storage<'a>,
    quads: Vec<[E4; 2]>,
}

fn reduce(gpu: &Gpu, groups: u32, terms: u32) {
    gpu.barrier();
    gpu.dispatch(device::RADIX_GRID, &[0, 0, groups], 1, terms);
}

fn grid(gpu: &mut Gpu, groups: u32) -> Proof<[E4; 6]> {
    reduce(gpu, groups, 6);
    gpu.finish(OUT..OUT + 48).map_err(failure)?;
    let raw = gpu.read(OUT..OUT + 48);
    Ok(std::array::from_fn(|i| radix4::read(&raw[8 * i..])))
}

pub(super) fn prepare<'a>(
    digits: &'a Digits<'_>,
    weights: Radix4Weights<'_>,
) -> Proof<Box<dyn DigitRange + 'a>> {
    let Radix4Weights {
        linear,
        high,
        low,
        tau_hi,
        tau_lo,
    } = weights;
    let rings = tau_hi.len();
    let data = linear.shape.data;
    let pads = linear.pads.len();
    if !rings.is_power_of_two()
        || !(128..=1 << 24).contains(&rings)
        || low.len() != 64
        || tau_lo.len() != 64
        || !(data..=rings).contains(&high.len())
        || pads > 64
        || data + pads != digits.live.len()
        || digits.live.len() > rings
        || digits.narrow != linear.shape.narrow
    {
        return Err(Unsupported);
    }
    let mut params = Vec::with_capacity(129 + 64 * pads);
    params.extend_from_slice(low);
    params.extend_from_slice(tau_lo);
    params.push(linear.scale);
    params.extend_from_slice(linear.pads.as_flattened());
    let mut gpu = Lease::new(&digits.engine.gpu, MODE).map_err(failure)?;
    let bins = gpu.alloc(BIN_WORDS as usize).map_err(|_| Unsupported)?;
    let mut shards = Vec::new();
    let size = rings.min(digits.capacity);
    let n = size as u32;
    // Nothing is returned to the transcript until all workspace is reserved.
    for (j, base) in (0..rings).step_by(size).enumerate() {
        let mut active = 2;
        let slots: Vec<u32> = (base..base + size)
            .map(|i| {
                if i >= digits.live.len() {
                    1
                } else if i < data && !digits.live[i] {
                    0
                } else {
                    active += 1;
                    active - 1
                }
            })
            .collect();
        let rows = gpu
            .alloc((4 * size + 4 + 32 * active as usize) * 8)
            .map_err(|_| Unsupported)?;
        let work = Work {
            rows,
            digits: digits.shards.get(j).map(|d| &d.bytes),
            n,
            active,
            base: base as u32,
            data: data as u32,
            pads: pads as u32,
            zero: if digits.narrow { 0xc000 } else { 0x8000 },
        };
        work.select(&gpu);
        let clear = if j == 0 {
            HIST..HIST + 98304 * 24
        } else {
            0..0
        };
        let end = gpu.upload_e4(LOW, &params);
        let high_end = if base < data {
            gpu.upload_e4(SRC, &high[base..(base + size).min(data)])
        } else {
            SRC
        };
        let tau = SRC + n * 8;
        let ids = gpu.upload_e4(tau, &tau_hi[base..base + size]);
        gpu.upload(ids, &slots);
        gpu.begin(LOW..end, clear).map_err(failure)?;
        if high_end > SRC {
            gpu.copy_upload(SRC..high_end);
        }
        gpu.copy_upload(tau..ids + n);
        gpu.barrier();
        gpu.stamp(1);
        let groups = (n / 128).min(4096);
        let p = work.params(0, active);
        gpu.dispatch(device::DIGIT_INIT, &p, groups, 3);
        reduce(&gpu, groups, 3);
        gpu.store(&work.rows, n * 32, OUT..OUT + 24);
        gpu.barrier();
        gpu.dispatch(device::DIGIT_HIST, &p, active.div_ceil(2).min(8192), 1);
        gpu.finish(0..0).map_err(failure)?;
        shards.push(work);
    }
    // Preserve bins across the host's prefix challenges. The engine may
    // serve another proof between range() and tail().
    gpu.begin(0..0, 0..0).map_err(failure)?;
    gpu.stamp(1);
    gpu.dispatch(device::DIGIT_BINS, &[1, 0], 1024, 1);
    gpu.store(&bins, 0, BINS..BINS + BIN_WORDS);
    gpu.barrier();
    gpu.dispatch(device::DIGIT_BINS, &[1, 1], 8, 1);
    gpu.finish(OUT..OUT + 512 * 16).map_err(failure)?;
    let quads = gpu
        .read(OUT..OUT + 512 * 16)
        .chunks_exact(16)
        .map(|v| [radix4::read(v), radix4::read(&v[8..])])
        .collect();
    Ok(Box::new(Range {
        engine: digits.engine,
        shards,
        params,
        bins,
        quads,
    }))
}

impl DigitRange for Range<'_> {
    fn quads(&self) -> &[[E4; 2]] {
        &self.quads
    }

    fn tail(
        self: Box<Self>,
        table: &[E4; 256],
        factors: &[[E4; 3]; 6],
        bind: &mut Radix4Bind<'_>,
    ) -> Proof<E4> {
        let mut gpu = Lease::new(&self.engine.gpu, MODE).map_err(failure)?;
        let mut fixed = [E4::ZERO; 5];
        let first = &self.shards[0];
        let table_end = gpu.upload_e4(40, table);
        gpu.upload_e4(table_end, factors.as_flattened());
        let end = gpu.upload_e4(LOW, &self.params);
        gpu.begin(40..end, 0..0).map_err(failure)?;
        gpu.stamp(1);
        gpu.load(&self.bins, 0..BIN_WORDS, BINS);
        gpu.barrier();
        gpu.dispatch(device::DIGIT_BINS, &[1, 2], 512, 6);
        let reply = bind(grid(&mut gpu, 512)?).ok_or(Sumcheck)?;
        fixed[..4].copy_from_slice(&reply);

        // Apply the previous challenge and compute the next grid in the
        // same submission. Low factors are shared across all shards.
        let n = first.n;
        let mut last = Vec::with_capacity(self.shards.len());
        for round in 0..=6 + n.ilog2() {
            let mut total = [E4::ZERO; 6];
            for (j, work) in self.shards.iter().enumerate() {
                work.select(&gpu);
                let end = if j == 0 { gpu.upload_e4(0, &fixed) } else { 0 };
                gpu.begin(0..end, 0..0).map_err(failure)?;
                gpu.stamp(1);
                if round == 0 {
                    if j == 0 {
                        work.bind(&gpu, 0, 65536, false);
                    }
                } else if round <= 6 {
                    let width = 128 >> round;
                    if j == 0 {
                        work.bind(&gpu, width, (work.pads + 2) * width / 2, true);
                    }
                    work.bind(&gpu, width, work.active * width / 2, false);
                    if round == 6 {
                        work.bind(&gpu, 1, n, false);
                    }
                } else {
                    let pairs = n >> (round - 6);
                    gpu.dispatch(
                        device::RADIX_BIND,
                        &[n, round - 5, pairs],
                        pairs.div_ceil(128),
                        1,
                    );
                    gpu.barrier();
                }
                let groups = if round < 6 {
                    let width = 64 >> round;
                    let pairs = work.active * width / 2;
                    let groups = pairs.div_ceil(128).min(4096);
                    gpu.dispatch(device::DIGIT_GRID, &work.params(width, pairs), groups, 1);
                    groups
                } else {
                    let pairs = n >> (round - 5);
                    if pairs == 0 {
                        gpu.load(&work.rows, 0..24, OUT);
                        gpu.finish(OUT..OUT + 24).map_err(failure)?;
                        let raw = gpu.read(OUT..OUT + 24);
                        last.push(std::array::from_fn(|i| radix4::read(&raw[8 * i..])));
                        continue;
                    }
                    let groups = pairs.div_ceil(128).min(4096);
                    gpu.dispatch(device::RADIX_GRID, &[n, round - 4, pairs], groups, 6);
                    groups
                };
                for (dst, value) in total.iter_mut().zip(grid(&mut gpu, groups)?) {
                    *dst = dst.add(value);
                }
            }
            if last.is_empty() {
                fixed[4] = bind(total).ok_or(Sumcheck)?[0];
            }
        }
        radix4::finish(last, fixed[2], fixed[3], bind)
    }
}
