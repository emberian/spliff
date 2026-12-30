//! Shared-column B4 tiling. All engines receive the same packed bits and
//! globally indexed key slice. A tile ending in a partial ring is zero padded.
use crate::{b4, CpuEngine, Scratch};
use spliff_core::{
    b4::{IMAGE, PRIMES},
    B4Ring, OneHotChunkSpec, PrivacyMode, TableSpec,
};
use spliff_prover::ProveError;

pub struct Tile<'a> {
    pub w: Vec<u32>,
    pub stride: usize,
    pub key: &'a [B4Ring],
    pub spec: TableSpec,
}

impl zeroize::Zeroize for Tile<'_> {
    fn zeroize(&mut self) {
        crate::wipe(&mut self.w);
    }
}

pub fn commit(
    columns: &[Vec<u8>],
    chunks: &[OneHotChunkSpec],
    run: impl FnMut(&Tile<'_>) -> Result<Vec<u32>, ProveError>,
) -> Result<Vec<u32>, ProveError> {
    commit_with_privacy(columns, chunks, PrivacyMode::default(), run)
}

pub fn commit_with_privacy(
    columns: &[Vec<u8>],
    chunks: &[OneHotChunkSpec],
    privacy: PrivacyMode,
    run: impl FnMut(&Tile<'_>) -> Result<Vec<u32>, ProveError>,
) -> Result<Vec<u32>, ProveError> {
    let (words, width) = spliff_prover::stage1::pack_binary(columns)?;
    commit_packed_with_privacy(&Scratch(words, privacy), width, chunks, privacy, run)
}

pub fn commit_packed(
    columns: &[Vec<u64>],
    width: usize,
    chunks: &[OneHotChunkSpec],
    run: impl FnMut(&Tile<'_>) -> Result<Vec<u32>, ProveError>,
) -> Result<Vec<u32>, ProveError> {
    commit_packed_with_privacy(columns, width, chunks, PrivacyMode::default(), run)
}

pub fn commit_packed_with_privacy(
    columns: &[Vec<u64>],
    width: usize,
    chunks: &[OneHotChunkSpec],
    privacy: PrivacyMode,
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
        // The global matrix includes padded rows. Check the entire chunk
        // even when two different tiles will commit its halves.
        let mut invalid = false;
        for column in columns {
            invalid |= b4::selector_weight::<64>(b, n, |i| column[i]) > 1;
        }
        if invalid {
            return Err(ProveError::InvalidRow);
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
        let end = start.saturating_add(65536).min(width);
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
        let tile = Scratch(
            Tile {
                w,
                stride,
                key: &keys,
                spec,
            },
            privacy,
        );
        let part = run(&tile)?;
        if part.len() != images.len() {
            return Err(ProveError::Layout);
        }
        for (pair, addend) in images.chunks_exact_mut(512).zip(part.chunks_exact(512)) {
            for ((dst, src), p) in pair
                .chunks_exact_mut(256)
                .zip(addend.chunks_exact(256))
                .zip(PRIMES)
            {
                let mut invalid = false;
                for (x, &v) in dst.iter_mut().zip(src) {
                    invalid |= v >= p;
                    let sum = x.wrapping_add(v);
                    *x = sum.min(sum.wrapping_sub(p));
                }
                if invalid {
                    return Err(ProveError::Layout);
                }
            }
        }
    }
    Ok(images)
}

impl CpuEngine {
    pub fn commit_tile(&self, t: &Tile<'_>) -> Vec<u32> {
        b4::check_selectors(&t.spec, &t.w, t.stride, 1, None);
        self.commit_validated_tile(t, PrivacyMode::default())
    }

    pub(super) fn commit_validated_tile(&self, t: &Tile<'_>, privacy: PrivacyMode) -> Vec<u32> {
        use rayon::prelude::*;
        assert!(t.stride > 0 && t.stride.is_multiple_of(8) && t.w.len().is_multiple_of(t.stride));
        assert_eq!(t.key.len(), t.stride / 8 * spliff_core::field::B4_RANK);
        let plan = b4::Plan::new(t.key);
        let active: Vec<_> = (0..(t.stride / 8) as u32).collect();
        let cols = t.w.len() / t.stride;
        let mut out = vec![0u32; cols * IMAGE];
        const BATCH: usize = 8;
        out.par_chunks_mut(BATCH * IMAGE)
            .zip(t.w.par_chunks(BATCH * t.stride))
            .for_each_init(
                || Scratch(Vec::<B4Ring>::new(), privacy),
                |cm, (dst, w_chunk)| {
                    crate::pin_current_rayon_worker();
                    plan.commit_into(self.isa, w_chunk, t.stride, &active, cm, privacy);
                    for (slot, c) in dst.chunks_exact_mut(512).zip(cm.iter()) {
                        slot[..256].copy_from_slice(&c.p1);
                        slot[256..].copy_from_slice(&c.p2);
                    }
                },
            );
        out
    }
}

/// Traverse the public key once. Each worker gathers just the rings of
/// its column batch covered by this key tile, including zero tail bits.
pub(super) fn packed(
    engine: &CpuEngine,
    fl: &spliff_prover::stage1::FoldedLayout,
    words: &[u64],
    privacy: PrivacyMode,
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
    if wr == 0
        || pack == 0
        || fl.k == 0
        || panels == 0
        || pack > panels.checked_next_power_of_two().ok_or(ProveError::Size)?
        || panels.checked_mul(fl.k).and_then(|n| n.checked_mul(wr)) != Some(words.len())
    {
        return Err(ProveError::Layout);
    }
    let blocks = wr.div_ceil(4);
    let rings = blocks.checked_mul(pack).ok_or(ProveError::Size)?;
    let rank = spliff_core::field::b4_rank_for_k(fl.k);
    let image_words = spliff_core::b4::image_words(rank);
    let size = panels.div_ceil(pack)
        .checked_mul(fl.k)
        .and_then(|n| n.checked_mul(image_words))
        .ok_or(ProveError::Size)?;
    let mut images = Vec::new();
    images.try_reserve_exact(size).map_err(|_| ProveError::Size)?;
    images.resize(size, 0u32);
    const TILE: usize = 128;
    const BATCH: usize = 8;
    for (b, key) in spliff_core::b4::key_tiles(rings, TILE).enumerate() {
        let plan = b4::Plan::for_rank(&key, rank);
        let len = key.len() / B4_RANK;
        let active: Vec<_> = (0..len as u32).collect();
        let stride = len * 8;
        images
            .par_chunks_mut(BATCH * image_words)
            .enumerate()
            .for_each_init(
                || {
                    (
                        Scratch(vec![0u32; BATCH * stride], privacy),
                        Scratch(Vec::<B4Ring>::new(), privacy),
                    )
                },
                |(buffer, part), (batch, dst)| {
                    // Later columns can only have fewer panels in the last
                    // pack. The first column bounds the whole SIMD batch.
                    let live = if privacy == PrivacyMode::ZkStructuralZeroSkip {
                        let first = batch * BATCH / fl.k * pack;
                        let available = (panels - first).min(pack) * blocks;
                        available.saturating_sub(b * TILE).min(len)
                    } else {
                        len
                    };
                    if live == 0 {
                        return;
                    }
                    crate::pin_current_rayon_worker();
                    let packed = &mut buffer[..dst.len() / image_words * stride];
                    for (a, col) in packed.chunks_exact_mut(stride).enumerate() {
                        let u = batch * BATCH + a;
                        let mut panel = u / fl.k * pack + b * TILE / blocks;
                        let mut offset = b * TILE % blocks;
                        let mut rest = col;
                        // Copy a contiguous span up to the next panel or tile
                        // boundary. Only the final ring of a row needs padding.
                        while !rest.is_empty() && panel < panels {
                            let take = (blocks - offset).min(rest.len() / 8);
                            let (span, tail) = rest.split_at_mut(take * 8);
                            let start = (panel * fl.k + u % fl.k) * wr + offset * 4;
                            let n = (wr - offset * 4).min(take * 4);
                            for (pair, &word) in span.chunks_exact_mut(2).zip(&words[start..start + n]) {
                                pair.copy_from_slice(&[word as u32, (word >> 32) as u32]);
                            }
                            span[n * 2..].fill(0);
                            rest = tail;
                            offset = 0;
                            panel += 1;
                        }
                        rest.fill(0);
                    }
                    plan.commit_into(engine.isa, packed, stride, &active[..live], part, privacy);
                    for (row, cm) in dst.chunks_exact_mut(512).zip(part.iter()) {
                        for ((chunk, coeff), p) in
                            row.chunks_exact_mut(256).zip([&cm.p1, &cm.p2]).zip(PRIMES)
                        {
                            for (v, &x) in chunk.iter_mut().zip(coeff) {
                                let sum = *v + x;
                                *v = sum.min(sum.wrapping_sub(p));
                            }
                        }
                    }
                },
            );
    }
    Ok(images)
}
