//! Structural-mode, non-leaf radix-four reduction. Shard across the
//! highest coordinates so a single descriptor stays below 2 GiB.
//! Every shard contributes to the same six evaluations before binding.
use crate::{
    device::{self, Gpu, Lease, Storage},
    resident::{decode, encode, failure, Proof},
    VulkanRdnaEngine,
};
use spliff_core::{PrivacyMode, E4};
use spliff_prover::{
    stage1::{Radix4Bind, Radix4Tail},
    ProveError::{Layout, Sumcheck, Unsupported},
};

// Mirrors radix4.glsl. The initial upload can overwrite the later
// partials and lookup table until all shards have expanded their rows.
const SHARD: usize = 1 << 24;
// 2^24 coefficients, their factored weights and the longest pad bank
// fit below the third-round table at 160 MiB.
const _: () = assert!(SHARD * 9 + (408 + 64 * 64) * 32 <= 160 << 20);
const OUT: u32 = 98304 * 8;

pub(crate) fn read(words: &[u32]) -> E4 {
    E4(std::array::from_fn(|i| decode(&words[2 * i..])))
}

pub fn run(
    engine: &VulkanRdnaEngine,
    input: &Radix4Tail<'_>,
    bind: &mut Radix4Bind<'_>,
) -> Proof<E4> {
    let rings = input.tau_hi.len();
    if !rings.is_power_of_two()
        || !(2048..=1 << 21).contains(&rings)
        || input.low.len() != 64
        || input.tau_lo.len() != 64
        || input.linear.shape.data > input.high.len()
        || input.high.len() > rings
        || input.linear.pads.len() > 64
        || input.digits.len() > rings * 512
        || !input.digits.len().is_multiple_of(512)
    {
        return Err(Unsupported);
    }
    let mut gpu = Lease::new(&engine.gpu, PrivacyMode::ZkStructuralZeroSkip).map_err(failure)?;
    if !gpu.int64 {
        return Err(Unsupported);
    }
    let mut n = (rings * 64).min(SHARD);
    while n * 66 > gpu.storage_limit() {
        n /= 2;
    }
    // Two E4 weights and one 16-bit code per coefficient. Allocate
    // everything before touching the transcript, so a miss can fall back.
    let shards = (0..rings * 64 / n)
        .map(|_| gpu.alloc(16 * n + n / 2).map_err(|_| Unsupported))
        .collect::<Proof<Vec<_>>>()?;
    let result = prove(&mut gpu, &shards, n as u32, input, bind);
    gpu.bind_aux(None);
    result
}

fn init(gpu: &mut Gpu, input: &Radix4Tail<'_>, base: usize, n: usize) -> Proof<()> {
    let l = input.linear;
    let mut params = vec![E4::ZERO; 5];
    params.extend(input.table);
    params.extend_from_slice(input.factors.as_flattened());
    params.extend_from_slice(input.low);
    params.extend_from_slice(input.tau_lo);
    params.push(l.scale);
    params.extend_from_slice(l.pads.as_flattened());
    let high = params.len() as u32;
    let start = base / 64;
    let end = (base + n) / 64;
    if start < input.high.len() {
        params.extend_from_slice(&input.high[start..end.min(input.high.len())]);
    }
    let tau = params.len() as u32;
    params.extend_from_slice(&input.tau_hi[start..end]);
    let digits = params.len() as u32 * 8;
    gpu.upload(0, &encode(params.into_iter().flat_map(|v| v.0)));
    let src =
        &input.digits[(base * 8).min(input.digits.len())..((base + n) * 8).min(input.digits.len())];
    let stop = digits + (src.len() / 4) as u32;
    gpu.upload_bytes(digits, src);
    gpu.begin(0..stop, 0..0).map_err(failure)?;
    gpu.stamp(1);
    gpu.dispatch(
        device::RADIX_INIT,
        &[
            n as u32,
            0,
            (src.len() / 8) as u32,
            high,
            tau,
            l.shape.data as u32,
            l.pads.len() as u32,
            base as u32,
            digits,
        ],
        n as u32 / 512,
        2,
    );
    gpu.barrier();
    Ok(())
}

fn prove(
    gpu: &mut Gpu,
    shards: &[Storage<'_>],
    n: u32,
    input: &Radix4Tail<'_>,
    bind: &mut Radix4Bind<'_>,
) -> Proof<E4> {
    let mut fixed = [E4::ZERO; 5];
    let mut last = Vec::with_capacity(shards.len());
    for step in 0..=n.ilog2() + 1 {
        let count = n >> step;
        let mut grid = [E4::ZERO; 6];
        for (j, shard) in shards.iter().enumerate() {
            gpu.bind_aux(Some(shard));
            if step == 0 {
                init(gpu, input, j * n as usize, n as usize)?;
                if j == 0 {
                    gpu.dispatch(device::RADIX_GRID, &[0, 1, 0], 512, 6);
                    gpu.barrier();
                }
            } else {
                let len = if j == 0 {
                    gpu.upload(0, &encode(fixed.iter().flat_map(|v| v.0)));
                    40
                } else {
                    0
                };
                gpu.begin(0..len, 0..0).map_err(failure)?;
                gpu.stamp(1);
                if step == 1 && j == 0 {
                    // All coefficients share the same 65,536 possible
                    // digit patterns, including the zero padding code.
                    gpu.dispatch(device::RADIX_INIT, &[n, 1], 512, 1);
                    gpu.barrier();
                } else if step >= 2 {
                    let pairs = n >> (step - 1);
                    gpu.dispatch(
                        device::RADIX_BIND,
                        &[n, step - 1, pairs],
                        pairs.div_ceil(256),
                        2,
                    );
                    gpu.barrier();
                }
            }
            if count == 0 {
                gpu.load(shard, 0..24, OUT);
                gpu.finish(OUT..OUT + 24).map_err(failure)?;
                let row = gpu.read(OUT..OUT + 24);
                last.push([read(row), read(&row[8..]), read(&row[16..])]);
                continue;
            }
            let groups = count.div_ceil(128).min(4096);
            gpu.dispatch(device::RADIX_GRID, &[n, step, count], groups, 6);
            gpu.barrier();
            gpu.dispatch(device::RADIX_GRID, &[0, 0, groups], 1, 6);
            gpu.finish(OUT..OUT + 48).map_err(failure)?;
            for (sum, words) in grid.iter_mut().zip(gpu.read(OUT..OUT + 48).chunks_exact(8)) {
                *sum = sum.add(read(words));
            }
        }
        if count != 0 {
            let reply = bind(grid).ok_or(Sumcheck)?;
            if step == 0 {
                fixed[..4].copy_from_slice(&reply);
            } else {
                fixed[4] = reply[0];
            }
        }
    }
    finish(last, fixed[2], fixed[3], bind)
}

// One row remains per allocation. Finish the high coordinates on the host.
pub(crate) fn finish(mut rows: Vec<[E4; 3]>, a: E4, b: E4, bind: &mut Radix4Bind<'_>) -> Proof<E4> {
    let mix = |pair: &[[E4; 3]], x: E4| -> [E4; 3] {
        std::array::from_fn(|j| pair[0][j].add(pair[1][j].sub(pair[0][j]).mul(x)))
    };
    while rows.len() > 1 {
        let grid = std::array::from_fn(|t| {
            rows.chunks_exact(2).fold(E4::ZERO, |sum, pair| {
                let [l, eq, w] = mix(pair, E4::from_scalar(t as u64));
                let q = w.mul(w.add(E4::ONE));
                let p4 = q.mul(q.sub(E4::from_scalar(2)));
                let p2 = q.sub(w).sub(w);
                sum.add(l.mul(w)).add(eq.mul(a.mul(p4).add(b.mul(p2))))
            })
        });
        let [x, ..] = bind(grid).ok_or(Sumcheck)?;
        for j in 0..rows.len() / 2 {
            rows[j] = mix(&rows[2 * j..], x);
        }
        rows.truncate(rows.len() / 2);
    }
    rows.first().map(|v| v[2]).ok_or(Layout)
}
