//! Split the public B4 key while the stacked key is still in the arena.
//! Only the two contractions cross back. The prover checks the exact
//! integer quotients, CRT reconstruction and digit ranges as usual.
use crate::{
    device::{self, Gpu, Lease, Storage},
    panel::shoup_pair,
    resident::{failure, Proof},
};
use spliff_core::{b4, B4Ring, B4_N, B4_RANK};
use spliff_prover::{stage1::FoldRow, ProveError};

const TAU: usize = 18;
const ROOT_WORDS: u32 = 2 * 256 * 4;
const _: () = assert!(B4_N == 256 && b4::TWIDDLE_WORDS >= ROOT_WORDS as usize);

fn roots() -> [u32; ROOT_WORDS as usize] {
    let mut table = [0; ROOT_WORDS as usize];
    let mut v = [1u32; 2];
    for j in 1u8..=255 {
        for (i, x) in v.iter_mut().enumerate() {
            *x = (u64::from(*x) * u64::from(b4::ROOTS[i]) % u64::from(b4::PRIMES[i])) as u32;
        }
        let f = 4 * j.reverse_bits() as usize;
        let r = 4 * (256 + j.wrapping_neg().reverse_bits() as usize);
        table[f..f + 4].copy_from_slice(&shoup_pair(v[0], v[1]));
        table[r..r + 4].copy_from_slice(&shoup_pair(b4::PRIMES[0] - v[0], b4::PRIMES[1] - v[1]));
    }
    table
}

pub(crate) struct Key<'a> {
    pub buffer: Storage<'a>,
    blocks: u32,
    panels: u32,
    pack: u32,
    width: u32,
    groups_per_batch: usize,
}

impl<'a> Key<'a> {
    // Allocation is optional. Without room for both spectra the caller
    // keeps the ordinary host route. The auxiliary binding is restored
    // to the resident trace by the caller.
    pub fn prepare(gpu: &mut Lease<'a>, width: u32, pack: u32, panels: u32) -> Proof<Option<Self>> {
        if !gpu.int64 {
            return Ok(None);
        }
        let blocks = width.div_ceil(256) * pack;
        // Keep the split key across groups. The input and output share
        // the arena, and the auxiliary descriptor also bounds the batch.
        let group_words = pack as usize * width as usize * 9 + TAU * 4 * B4_RANK * 512;
        let spectral_rows = gpu.storage_limit() / (blocks as usize * 2 * B4_N * 4);
        let groups_per_batch = (panels.div_ceil(pack) as usize)
            .min(((device::ARENA_WORDS - ROOT_WORDS) as usize) / group_words)
            .min(spectral_rows.saturating_sub(4 * B4_RANK) / TAU);
        if groups_per_batch == 0 {
            return Ok(None);
        }
        let words = (4 * B4_RANK + groups_per_batch * TAU) * blocks as usize * 2 * B4_N;
        let Ok(buffer) = gpu.alloc(words) else {
            return Ok(None);
        };
        gpu.bind_aux(Some(&buffer));
        gpu.upload(0, &roots());
        gpu.begin(0..ROOT_WORDS, 0..0).map_err(failure)?;
        gpu.stamp(1);
        gpu.dispatch(
            device::QUOTIENT_NTT,
            &[blocks, b4::TWIDDLE_WORDS as u32, 0, 0, 0, 0],
            blocks,
            B4_RANK as u32,
        );
        gpu.finish(0..0).map_err(failure)?;
        Ok(Some(Self {
            buffer,
            blocks,
            panels,
            pack,
            width,
            groups_per_batch,
        }))
    }

    pub fn contract(&self, gpu: &mut Gpu, z: &[FoldRow]) -> Proof<Vec<[B4Ring; 2]>> {
        if z.len() != (self.width * self.panels) as usize {
            return Err(ProveError::Layout);
        }
        gpu.bind_aux(Some(&self.buffer));
        let mut out = Vec::new();
        let rows = self.groups_per_batch * self.pack as usize * self.width as usize;
        for chunk in z.chunks(rows) {
            let panels = chunk.len() as u32 / self.width;
            let batch = panels.div_ceil(self.pack) * TAU as u32;
            gpu.upload(0, &roots());
            let dst = gpu
                .upload_digits(ROOT_WORDS, chunk.as_flattened())
                .map_err(failure)?;
            let range = dst..dst + batch * 4 * B4_RANK as u32 * 512;
            gpu.begin(0..dst, 0..0).map_err(failure)?;
            gpu.stamp(1);
            gpu.dispatch(
                device::QUOTIENT_NTT,
                &[
                    self.blocks,
                    ROOT_WORDS,
                    self.width,
                    panels,
                    self.pack,
                    gpu.zero_skip(),
                ],
                self.blocks,
                batch,
            );
            gpu.barrier();
            gpu.dispatch(
                device::QUOTIENT_DOT,
                &[self.blocks, dst],
                8 * B4_RANK as u32,
                batch,
            );
            gpu.finish(range.clone()).map_err(failure)?;
            out.extend(gpu.read(range).chunks_exact(1024).map(|pair| {
                std::array::from_fn(|d| {
                    let x = &pair[512 * d..][..512];
                    B4Ring {
                        p1: x[..256].try_into().unwrap(),
                        p2: x[256..].try_into().unwrap(),
                    }
                })
            }));
        }
        Ok(out)
    }
}
