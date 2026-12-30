//! Shared-column B4 tiling. All engines receive the same packed bits and
//! globally indexed key slice. A tile ending in a partial ring is zero padded.
use crate::{b4, CpuEngine};
use spliff_core::{
    b4::{OneHotPlan, IMAGE, PRIMES},
    B4Ring, OneHotChunkSpec, TableSpec,
};
use spliff_prover::ProveError;

pub struct Tile<'a> {
    pub w: Vec<u32>,
    pub stride: usize,
    pub key: &'a [B4Ring],
    pub spec: TableSpec,
}

pub fn commit(
    columns: &[Vec<u8>],
    chunks: &[OneHotChunkSpec],
    run: impl FnMut(&Tile<'_>) -> Result<Vec<u32>, ProveError>,
) -> Result<Vec<u32>, ProveError> {
    let (words, width) = spliff_prover::stage1::pack_binary(columns)?;
    commit_packed(&words, width, chunks, run)
}

pub fn commit_packed(
    columns: &[Vec<u64>],
    width: usize,
    chunks: &[OneHotChunkSpec],
    mut run: impl FnMut(&Tile<'_>) -> Result<Vec<u32>, ProveError>,
) -> Result<Vec<u32>, ProveError> {
    if width == 0
        || !(1..=128).contains(&columns.len())
        || columns.iter().any(|c| {
            c.len() != width.div_ceil(64)
                || (width % 64 != 0 && c[width / 64] >> (width % 64) != 0)
        })
    {
        return Err(ProveError::Layout);
    }
    let mut images = vec![0u32; columns.len() * IMAGE];
    let mut by_tile = vec![Vec::new(); width.div_ceil(65536)];
    for &c in chunks {
        let b = c.base_wire as usize;
        let n = 1usize
            .checked_shl(c.log_width.into())
            .ok_or(ProveError::Layout)?;
        if b >= width || n > width - b {
            return Err(ProveError::Layout);
        }
        // Chunks crossing a tile boundary stay dense on both sides.
        if n <= 65536 - b % 65536 {
            by_tile[b / 65536].push(OneHotChunkSpec {
                base_wire: (b % 65536) as u32,
                ..c
            });
        }
    }
    for (i, (keys, onehot_chunks)) in spliff_core::b4::key_tiles(width.div_ceil(256), 256)
        .zip(by_tile)
        .enumerate()
    {
        let start = i * 65536;
        let end = (start + 65536).min(width);
        let stride = (keys.len() / spliff_core::field::B4_RANK) * 8;
        let mut w = vec![0; stride * columns.len()];
        for (dst, c) in w.chunks_exact_mut(stride).zip(columns) {
            for (pair, &word) in dst.chunks_exact_mut(2).zip(&c[start / 64..end.div_ceil(64)]) {
                pair.copy_from_slice(&[word as u32, (word >> 32) as u32]);
            }
        }
        let spec = TableSpec {
            name: String::new(),
            num_wires: (stride * 32) as u32,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks,
            constraints: vec![],
            forward_schedule: vec![],
        };
        let part = run(&Tile {
            w,
            stride,
            key: &keys,
            spec,
        })?;
        if part.len() != images.len() {
            return Err(ProveError::Layout);
        }
        for (i, (dst, v)) in images.iter_mut().zip(part).enumerate() {
            let p = PRIMES[i / 256 % 2];
            if v >= p {
                return Err(ProveError::Layout);
            }
            let sum = *dst + v;
            *dst = sum.min(sum.wrapping_sub(p));
        }
    }
    Ok(images)
}

impl CpuEngine {
    pub fn commit_tile(&self, t: &Tile<'_>) -> Vec<u32> {
        use rayon::prelude::*;
        let hot = OneHotPlan::new(&t.spec, 1);
        if !hot.chunks.is_empty() {
            let _ = b4::Selectors::new(&t.w, &hot);
        }
        let plan = b4::Plan::new(t.key);
        let active: Vec<_> = (0..(t.stride / 8) as u32).collect();
        let cols = t.w.len() / t.stride;
        let mut out = vec![0u32; cols * IMAGE];
        const BATCH: usize = 8;
        out.par_chunks_mut(BATCH * IMAGE)
            .zip(t.w.par_chunks(BATCH * t.stride))
            .for_each(|(dst, w_chunk)| {
                crate::pin_current_rayon_worker();
                let cm = plan.commit(self.isa, w_chunk, t.stride, &active);
                for (slot, c) in dst.chunks_exact_mut(512).zip(cm) {
                    slot[..256].copy_from_slice(&c.p1);
                    slot[256..].copy_from_slice(&c.p2);
                }
            });
        out
    }
}

/// Traverse the public key once. Each worker gathers just the rings of
/// its column batch covered by this key tile, including zero tail bits.
pub(super) fn packed(
    engine: &CpuEngine,
    fl: &spliff_prover::stage1::FoldedLayout,
    words: &[u64],
) -> Result<Vec<u32>, ProveError> {
    use rayon::prelude::*;
    use spliff_core::field::B4_RANK;
    let ([wr], [pack], [panels]) = (
        fl.w_rings.as_slice(),
        fl.c_pack.as_slice(),
        fl.p_cnt.as_slice(),
    ) else {
        return Err(ProveError::Layout);
    };
    let (wr, pack, panels) = (*wr, *pack, *panels);
    if wr == 0 || pack == 0 || fl.k == 0 || words.len() != panels * fl.k * wr {
        return Err(ProveError::Layout);
    }
    let blocks = wr.div_ceil(4);
    let rank = spliff_core::field::b4_rank_for_k(fl.k);
    let image_words = spliff_core::b4::image_words(rank);
    let mut images = vec![0u32; panels.div_ceil(pack) * fl.k * image_words];
    const TILE: usize = 128;
    const BATCH: usize = 32;
    for (b, key) in spliff_core::b4::key_tiles(blocks * pack, TILE).enumerate() {
        let plan = b4::Plan::for_rank(&key, rank);
        let len = key.len() / B4_RANK;
        let active: Vec<_> = (0..len as u32).collect();
        let stride = len * 8;
        images
            .par_chunks_mut(BATCH * image_words)
            .enumerate()
            .for_each(|(batch, dst)| {
                let mut packed = vec![0u32; dst.len() / image_words * stride];
                for (a, col) in packed.chunks_exact_mut(stride).enumerate() {
                    let u = batch * BATCH + a;
                    for (r, ring) in col.chunks_exact_mut(8).enumerate() {
                        let block = b * TILE + r;
                        let panel = u / fl.k * pack + block / blocks;
                        let first = block % blocks * 4;
                        let start = (panel * fl.k + u % fl.k) * wr + first;
                        if panel < panels {
                            for (pair, &word) in
                                ring.chunks_exact_mut(2).zip(&words[start..][..wr - first])
                            {
                                pair.copy_from_slice(&[word as u32, (word >> 32) as u32]);
                            }
                        }
                    }
                }
                let part = plan.commit(engine.isa, &packed, stride, &active);
                for (row, cm) in dst.chunks_exact_mut(512).zip(part) {
                    for ((chunk, coeff), p) in
                        row.chunks_exact_mut(256).zip([cm.p1, cm.p2]).zip(PRIMES)
                    {
                        for (v, x) in chunk.iter_mut().zip(coeff) {
                            let sum = *v + x;
                            *v = sum.min(sum.wrapping_sub(p));
                        }
                    }
                }
            });
    }
    Ok(images)
}
