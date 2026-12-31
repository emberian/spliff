//! Compute A_lo Z and A_hi Z before releasing the resident B4 key.
//! Keep the host responsible for CRT reconstruction and exact quotients.
use super::*;

fn twiddles() -> [u32; 1024] {
    let mut out = [1; 1024];
    for (i, (p, root)) in spliff_core::b4::PRIMES
        .into_iter()
        .zip(spliff_core::b4::ROOTS)
        .enumerate()
    {
        let mut w = 1;
        for k in 1u8..=255 {
            w = (u64::from(w) * u64::from(root) % u64::from(p)) as u32;
            out[256 * i + k.reverse_bits() as usize] = w;
            out[512 + 256 * i + k.wrapping_neg().reverse_bits() as usize] = p - w;
        }
    }
    out
}

pub(super) fn run(
    state: &mut State<'_>,
    table: usize,
    z: &[FoldRow],
) -> Proof<Vec<[B4Ring; 2]>> {
    let fl = state.layout;
    let spec = state.tables.tables.get(table).ok_or(ProveError::Layout)?;
    let width = spec.num_wires as usize;
    let (_, pack, np) = fl.b4_geometry(table).ok_or(ProveError::Layout)?;
    let blocks = pack * width.div_ceil(256);
    let batch = np.div_ceil(pack) * TAU;
    let sparse = u32::from(state.privacy == PrivacyMode::ZkStructuralZeroSkip);
    let words = batch * 4 * CM_WORDS;
    let gpu = &mut *state.gpu;
    if z.len() != np * width
        || blocks == 0
        || blocks > gpu.key_blocks * 256
        || words * 4 > RING_BYTES
    {
        return Err(ProveError::Unsupported);
    }
    let key_bytes = blocks * 4 * CM_WORDS * 4;
    let spec_bytes = batch * blocks * 512 * 4;
    let bytes = key_bytes + spec_bytes + std::mem::size_of_val(z);
    let base = gpu.d.alloc(bytes).map_err(|_| ProveError::Unsupported)?;
    let freq = base + key_bytes as u64;
    let input = freq + spec_bytes as u64;
    let compute = |gpu: &mut Session| -> Result<Vec<[B4Ring; 2]>> {
        let key = gpu.d.function(c"quotient_key")?;
        let transform = gpu.d.function(c"quotient_z")?;
        let dot = gpu.d.function(c"quotient_dot")?;
        gpu.begin()?;
        gpu.stage_copy(gpu.program, &twiddles())?;
        gpu.stage_digits(input, z.as_flattened())?;
        gpu.times.upload_bytes += 4096;
        let blocks = blocks as u32;
        let batch = batch as u32;
        gpu.start_interval("quotient_key")?;
        launch!(gpu,@key,[blocks,2*B4_RANK as u32,1],128,gpu.key,gpu.program,base,blocks,u32::from(gpu.imma.is_some()));
        gpu.end_interval()?;
        gpu.start_interval("quotient_z")?;
        launch!(gpu,@transform,[blocks,batch,2],128,input,gpu.program,freq,width as u32,np as u32,pack as u32,blocks,sparse);
        gpu.end_interval()?;
        gpu.start_interval("quotient_dot")?;
        launch!(gpu,@dot,[8*B4_RANK as u32,batch,1],256,base,freq,gpu.ring,blocks);
        gpu.end_interval()?;
        let result = gpu
            .read(gpu.ring, words)?
            .chunks_exact(1024)
            .map(|chunk| {
                std::array::from_fn(|d| {
                    let plane = &chunk[d * 512..][..512];
                    B4Ring {
                        p1: plane[..256].try_into().unwrap(),
                        p2: plane[256..].try_into().unwrap(),
                    }
                })
            })
            .collect();
        gpu.complete();
        Ok(result)
    };
    let result = compute(gpu);
    gpu.retire_buffers(&[base]).map_err(failure)?;
    result.map_err(failure)
}
