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
    mut run: impl FnMut(&Tile<'_>) -> Result<Vec<u32>, ProveError>,
) -> Result<Vec<u32>, ProveError> {
    let width = columns.first().ok_or(ProveError::Layout)?.len();
    if width == 0 || columns.len() > 128 || columns.iter().any(|c| c.len() != width) {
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
            for (x, bits) in dst.iter_mut().zip(c[start..end].chunks(32)) {
                *x = bits
                    .iter()
                    .rev()
                    .fold(0u32, |a, &b| (a << 1) | u32::from(b));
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
        let plan = b4::Plan::new(t.key);
        let active: Vec<_> = (0..(t.stride / 8) as u32).collect();
        let hot = OneHotPlan::new(&t.spec, 1);
        let cm = match b4::Selectors::new(&t.w, &hot) {
            Some(sel) => plan.commit_selected(self.isa, t.stride, &active, &hot, &sel),
            None => plan.commit(self.isa, &t.w, t.stride, &active),
        };
        let mut out = Vec::with_capacity(cm.len() * 512);
        for c in cm {
            out.extend(c.p1);
            out.extend(c.p2);
        }
        out
    }
}
