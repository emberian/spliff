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

pub(super) fn run(state: &mut State<'_>, z: &[FoldRow]) -> Proof<Vec<[B4Ring; 2]>> {
    let fl = state.layout;
    let [spec] = state.tables.tables.as_slice() else {
        return Err(ProveError::Unsupported);
    };
    let width = spec.num_wires as usize;
    let np = fl.p_cnt[0];
    let pack = fl.c_pack[0];
    let blocks = pack * width.div_ceil(256);
    let batch = np.div_ceil(pack) * 18;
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
    let compute = |gpu: &mut Session| -> Result<Vec<u32>> {
        let key = gpu.d.function(c"quotient_key")?;
        let transform = gpu.d.function(c"quotient_z")?;
        let dot = gpu.d.function(c"quotient_dot")?;
        gpu.begin()?;
        gpu.setup_copy(gpu.program, &twiddles())?;
        let h = gpu.queues[0].host;
        for (i, chunk) in z.as_flattened().chunks(INPUT_WORDS * 2).enumerate() {
            // SAFETY: FoldRow has 18 i16 values. Every chunk is a whole
            // number of u32 words, and the queue is idle before reuse.
            unsafe {
                h.cast::<i16>()
                    .copy_from_nonoverlapping(chunk.as_ptr(), chunk.len());
                gpu.d.upload(
                    gpu.compute,
                    input + (i * INPUT_WORDS * 4) as u64,
                    h,
                    chunk.len() / 2,
                )?;
            }
            gpu.d.sync(gpu.compute)?;
        }
        gpu.times.upload_bytes += (4096 + std::mem::size_of_val(z)) as u64;
        let blocks = blocks as u32;
        let batch = batch as u32;
        launch!(gpu,@key,[blocks,2*B4_RANK as u32,1],128,gpu.key,gpu.program,base,blocks,u32::from(gpu.imma.is_some()));
        launch!(gpu,@transform,[blocks,batch,2],128,input,gpu.program,freq,width as u32,np as u32,pack as u32,blocks);
        launch!(gpu,@dot,[8*B4_RANK as u32,batch,1],256,base,freq,gpu.ring,blocks);
        let result = gpu.read(gpu.ring, words)?;
        gpu.complete();
        Ok(result)
    };
    let result = compute(gpu);
    gpu.d.clear(gpu.compute, base, bytes).map_err(failure)?;
    gpu.d.sync(gpu.compute).map_err(failure)?;
    gpu.d.free(base).map_err(failure)?;
    Ok(result
        .map_err(failure)?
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
        .collect())
}
