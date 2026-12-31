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
const _: () = assert!(3 * SRC + (1 << 20) <= ARENA_WORDS);

// Four E4s for each high row and its maps, four for the two common
// slots' weights, then one row per active slot at materialization.
fn workspace_words(rows: usize, active: usize, pitch: usize) -> Proof<usize> {
    if rows > MAX_SHARD || !(2..=rows + 2).contains(&active) || !matches!(pitch, 8 | 16) {
        return Err(Unsupported);
    }
    // Even at MAX_SHARD the full workspace fits in 32-bit word offsets.
    Ok((4 * rows + 4 + pitch * active) * 8)
}

pub(super) fn shard_capacity(
    mut capacity: usize,
    block: usize,
    pitch: usize,
    max_bytes: usize,
) -> Proof<usize> {
    if !capacity.is_power_of_two() || capacity > MAX_SHARD || block == 0 {
        return Err(Unsupported);
    }
    while capacity >= block {
        if workspace_words(capacity, capacity + 2, pitch)? <= max_bytes / 4 {
            return Ok(capacity);
        }
        capacity /= 2;
    }
    Err(Unsupported)
}

struct Work<'a> {
    rows: Storage<'a>,
    digits: Option<&'a Storage<'a>>,
    n: u32,
    active: u32,
    base: u32,
    data: u32,
    pads: u32,
    zero: u32,
    pitch: u32,
}

impl Work<'_> {
    fn select(&self, gpu: &Gpu) {
        gpu.bind_aux(Some(&self.rows));
        gpu.bind_digits(self.digits);
    }

    fn params(&self, step: u32, count: u32) -> [u32; 10] {
        [
            self.n, step, count, 0, 0, self.data, self.pads, self.base, self.zero, self.pitch,
        ]
    }

    fn bind(&self, gpu: &Gpu, width: u32, count: u32, low: bool) {
        // Only the low pass runs until the bind output fits a slot.
        // It saves the coins needed to regenerate wider inputs from BOUND.
        if !low && width / 2 > self.pitch {
            return;
        }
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
    sets: Option<device::ShardSets<'a>>,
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

// The two expanded vectors cost 2 GiB at 2^25 rings. Only the factors
// cross the bus for a point. The shader expands them directly into the
// shard's high rows, using the global ring index.
pub(super) enum Weights<'a> {
    Dense(&'a [E4]),
    Product(Vec<E4>, Vec<E4>),
}

impl Weights<'_> {
    pub(super) fn point(point: &[E4]) -> Proof<Self> {
        use spliff_verify::tensor_bin1::eq_e4;
        if point.len() > MAX_LOGICAL_RINGS.ilog2() as usize {
            return Err(Unsupported);
        }
        let (lo, hi) = point.split_at(point.len() / 2);
        Ok(Self::Product(eq_e4(lo), eq_e4(hi)))
    }

    fn len(&self) -> usize {
        match self {
            Self::Dense(v) => v.len(),
            Self::Product(lo, hi) => lo.len() * hi.len(),
        }
    }

    // Called during preparation while the same lease spans all shards.
    // Return the low factor length, or zero for already-dense weights.
    fn upload(&self, gpu: &Gpu, dst: u32, start: usize, end: usize) -> u32 {
        match self {
            Self::Dense(v) => {
                if start < end {
                    let stop = gpu.upload_e4(dst, &v[start..end]);
                    gpu.copy_upload(dst..stop);
                }
                0
            }
            Self::Product(lo, hi) => {
                if start == 0 {
                    let mid = gpu.upload_e4(dst, lo);
                    let stop = gpu.upload_e4(mid, hi);
                    gpu.copy_upload(dst..stop);
                }
                lo.len() as u32
            }
        }
    }
}

#[test]
fn factored_weights_match_dense_shards() {
    for bits in [0, 1, 9, 14] {
        let point: Vec<_> = (0..bits).map(|i| E4([i + 2, 3, 4, i])).collect();
        let expected = spliff_verify::tensor_bin1::eq_e4(&point);
        let weights = Weights::point(&point).unwrap();
        assert_eq!(weights.len(), expected.len());
        let Weights::Product(lo, hi) = weights else {
            unreachable!()
        };
        for (i, &value) in expected.iter().enumerate() {
            assert_eq!(lo[i % lo.len()].mul(hi[i / lo.len()]), value);
        }
    }
    assert!(matches!(Weights::point(&[E4::ONE; 26]), Err(Unsupported)));
    let Weights::Product(lo, hi) = Weights::point(&[E4::ONE; 25]).unwrap() else {
        unreachable!()
    };
    assert_eq!(lo.len() + hi.len(), 12_288);
}

#[test]
fn range_workspace_and_shard_limits() {
    for (pitch, full) in [(16, (640 << 20) + 1152), (8, (384 << 20) + 640)] {
        let words = workspace_words(MAX_SHARD, MAX_SHARD + 2, pitch).unwrap();
        assert_eq!(words * 4, full);
        let capacity = |bytes| shard_capacity(MAX_SHARD, 128, pitch, bytes);
        assert_eq!(capacity(full).unwrap(), MAX_SHARD);
        assert_eq!(capacity(full - 1).unwrap(), MAX_SHARD / 2);
        assert!(matches!(capacity(0), Err(Unsupported)));
    }
    assert!(matches!(workspace_words(128, 131, 8), Err(Unsupported)));
    assert!(matches!(workspace_words(128, 2, 4), Err(Unsupported)));
    assert!(matches!(
        shard_capacity(129, 128, 8, usize::MAX),
        Err(Unsupported)
    ));
}

pub(super) fn prepare<'a>(
    digits: &'a Digits<'_>,
    linear: &spliff_verify::pcs::layers::Linear<'_>,
    low: &[E4],
    tau_lo: &[E4],
    high: Weights<'_>,
    tau_hi: Weights<'_>,
) -> Proof<Box<dyn DigitRange + 'a>> {
    let rings = tau_hi.len();
    let data = linear.shape.data;
    let pads = linear.pads.len();
    if !rings.is_power_of_two()
        || !(128..=MAX_LOGICAL_RINGS).contains(&rings)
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
    // The histogram is no longer needed at OUT in the tail. Each shard
    // writes six field elements there before the single round readback.
    if rings / size > ((BINS - OUT) / 48) as usize {
        return Err(Unsupported);
    }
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
            .alloc(workspace_words(size, active as usize, digits.pitch)?)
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
            pitch: digits.pitch as u32,
        };
        work.select(&gpu);
        let clear = if j == 0 {
            HIST..HIST + 98304 * 24
        } else {
            0..0
        };
        let end = gpu.upload_e4(LOW, &params);
        gpu.begin(LOW..end, clear).map_err(failure)?;
        let mut p = work.params(0, active);
        p[3] = high.upload(&gpu, SRC, base, (base + size).min(data));
        p[4] = tau_hi.upload(&gpu, 2 * SRC, base, base + size);
        gpu.upload(3 * SRC, &slots);
        gpu.copy_upload(3 * SRC..3 * SRC + n);
        gpu.barrier();
        gpu.stamp(1);
        let groups = (n / 128).min(4096);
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
    // Reserve the descriptor pool before returning any transcript input.
    let sets = gpu
        .shard_sets(shards.iter().skip(1).map(|s| (&s.rows, s.digits)))
        .map_err(|_| Unsupported)?;
    Ok(Box::new(Range {
        engine: digits.engine,
        sets,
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
        let final_round = 6 + n.ilog2();
        // begin binds the ordinary set (shard zero). All additional sets
        // are immutable, including while the command buffer is recorded.
        first.select(&gpu);
        for round in 0..=final_round {
            let end = gpu.upload_e4(0, &fixed);
            gpu.begin(0..end, 0..0).map_err(failure)?;
            gpu.stamp(1);
            for (j, work) in self.shards.iter().enumerate() {
                if j != 0 {
                    // The previous reduction must finish reading PARTIAL
                    // before the next shard overwrites that shared area.
                    gpu.barrier();
                    self.sets
                        .as_ref()
                        .expect("reserved shard sets")
                        .bind(&gpu, j - 1);
                }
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
                        gpu.load(&work.rows, 0..24, OUT + 24 * j as u32);
                        continue;
                    }
                    let groups = pairs.div_ceil(128).min(4096);
                    gpu.dispatch(device::RADIX_GRID, &[n, round - 4, pairs], groups, 6);
                    groups
                };
                gpu.barrier();
                gpu.dispatch(device::RADIX_GRID, &[0, 6 * j as u32, groups], 1, 6);
            }
            let stride = if round == final_round { 24 } else { 48 };
            let output = OUT..OUT + stride * self.shards.len() as u32;
            gpu.finish(output.clone()).map_err(failure)?;
            let raw = gpu.read(output);
            if round == final_round {
                for row in raw.chunks_exact(24) {
                    last.push(std::array::from_fn(|i| radix4::read(&row[8 * i..])));
                }
                break;
            }
            let mut total = [E4::ZERO; 6];
            for row in raw.chunks_exact(48) {
                for (dst, value) in total.iter_mut().zip(row.chunks_exact(8)) {
                    *dst = dst.add(radix4::read(value));
                }
            }
            fixed[4] = bind(total).ok_or(Sumcheck)?[0];
        }
        radix4::finish(last, fixed[2], fixed[3], bind)
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn batched_shard_rounds_match_dense() {
    const WIDTH: usize = 1024;
    const CAPACITY: usize = WIDTH / 8;
    let engine = VulkanRdnaEngine::try_new().unwrap();
    // Four descriptors, including a fully absent shard. The second
    // case puts the two fresh pads on opposite sides of a boundary.
    for (rings, narrow) in [(3 * CAPACITY - 17, true), (2 * CAPACITY + 1, false)] {
        let source = DigitSource {
            rings,
            narrow,
            read: &|i| {
                if i % 7 == 0 {
                    [0; 64]
                } else {
                    std::array::from_fn(|k| ((i * 193 + k * 97) as i16 >> 1) as i32)
                }
            },
        };
        for pitch in [16, 8] {
            let handle = upload_with_pitch(&engine, source, WIDTH, CAPACITY, pitch).unwrap();
            let mut digits = vec![0; rings * 512];
            handle.download(&mut digits).unwrap();
            for factored in [false, true] {
                crate::tests::digits::check_range(
                    &*handle, &digits, rings, narrow, WIDTH, factored,
                );
            }
        }
    }
}
