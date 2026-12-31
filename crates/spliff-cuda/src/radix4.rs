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
    reserved: u32,
}

const BYTES: usize = size_of::<E4>();
const _: () = assert!(BYTES == 32 && size_of::<Input>() == 48);

fn limbs(values: &[E4]) -> &[u64] {
    // SAFETY: E4 is repr(C), four u64s with no padding.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), 4 * values.len()) }
}

fn element(words: &[u32]) -> E4 {
    E4(std::array::from_fn(|i| {
        u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32)
    }))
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
    let bytes = params_bytes + input.digits.len() + (n / 2) * 3 * BYTES;
    let ptr = gpu.d.alloc(bytes).map_err(|_| ProveError::Unsupported)?;
    let digits = ptr + params_bytes as u64;
    let rows = digits + input.digits.len() as u64;
    let args = Input {
        params: ptr,
        digits,
        high: ptr + (params_len * BYTES) as u64,
        tau: ptr + ((params_len + input.high.len()) * BYTES) as u64,
        data: linear.shape.data as u32,
        padded: (input.digits.len() / 8) as u32,
        pads: linear.pads.len() as u32,
        reserved: 0,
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
        gpu.stage_bytes(digits, input.digits)?;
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
