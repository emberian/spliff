//! Checked host side of the PTX ABI. No input-dependent schedule or ring mask.
use crate::driver::Result;
use spliff_core::{BitSliceOp, PrivacyMode, TableSpec};
pub const CAP: usize = 65536;
pub const MAX_K: usize = 1024;
// The positive offset in fold_commitments must dominate all negative
// products. This is checked independently of the i64 accumulator width.
const _: () = assert!(MAX_K * 127 <= 131072);
pub const MAX_SELECTORS: usize = 1 << 24;
pub const RING_BYTES: usize = 16 << 20;
pub const KEY_WORDS: usize = spliff_core::field::B4_RANK * 2 * CAP;
pub const IMMA_KEY_WORDS: usize = 8 * 2 * CAP;
pub const CM_WORDS: usize = spliff_core::field::B4_RANK * 2 * 256;
include!("limits.rs");
pub const PLAN_WORDS: usize = 1 << 23;
pub const INPUT_WORDS: usize = (1 << 22) + MAX_K / 2;
pub const PROJECTIONS: usize = 256;
pub use spliff_core::b4::{simd_twiddles as twiddles, TWIDDLE_WORDS};

pub struct Plan {
    pub physical: u32,
    pub hot_offset: u32,
    pub hot_count: u32,
    pub data: Vec<u32>,
    pub groups: u32,
    pub pair_offset: u32,
    pub pairs: u32,
    pub vwords: u32,
    pub words: u32,
    pub wires: u32,
    pub pack: u32,
    pub columns: u32,
    pub batch: usize,
}

impl Plan {
    pub fn compact(hash: crate::CompactHash, columns: usize) -> Result<Self> {
        if !(32..=MAX_K).contains(&columns) || !columns.is_multiple_of(32) {
            return Err("compact column count must be a multiple of 32 up to 1024".into());
        }
        let (width, pairs) = hash.dimensions();
        let pack = (CAP / width).min(64);
        let words = (pack * width).div_ceil(256) * 8;
        let vwords = (pack * pairs).div_ceil(128) * 4;
        let batch = (RING_BYTES / ((words + vwords) * columns * 4)).min(64);
        if batch == 0 {
            return Err("compact panel too large".into());
        }
        Ok(Self {
            physical: 0,
            hot_offset: 0,
            hot_count: 0,
            data: vec![u32::MAX; 8],
            groups: 0,
            pair_offset: 8,
            pairs: pairs as u32,
            vwords: vwords as u32,
            words: words as u32,
            wires: width as u32,
            pack: pack as u32,
            columns: columns as u32,
            batch,
        })
    }

    pub fn new(spec: &TableSpec, pack: usize, columns: usize, mode: PrivacyMode) -> Result<Self> {
        let width = spec.num_wires as usize;
        if !(2..=MAX_WIDTH).contains(&width)
            || !(1..=(CAP / width).clamp(1, 64)).contains(&pack)
            || spec.public_ties as usize > width - 2
            || spec.num_hints as usize > MAX_WIDTH
            || !(32..=MAX_K).contains(&columns)
            || !columns.is_multiple_of(32)
        {
            return Err("unsupported CUDA panel shape".into());
        }
        let words = (pack * width).div_ceil(256) * 8;
        let mut data = vec![0u32; 64];
        let mut levels: Vec<Vec<[u32; 10]>> = Vec::new();
        let schedule = spec.lower_popcounts().ok_or("invalid PopCount schedule")?;
        let scratch = if schedule.len() == spec.forward_schedule.len() {
            0
        } else {
            spliff_core::srel::POPCOUNT_SCRATCH
        };
        let planes = width + scratch;
        let mut last_read = vec![0usize; planes];
        let mut last_write = vec![0usize; planes];
        let mut active = vec![false; planes];
        active[1] = true;
        // Schedule by dependency depth. Include anti-dependencies and
        // overwritten destinations. Instructions within a level are independent.
        for op in &spec.forward_schedule {
            if matches!(op,BitSliceOp::Hint{hint_idx,..} if *hint_idx>=spec.num_hints) {
                return Err("hint index out of bounds".into());
            }
        }
        let public = (0..spec.public_ties).map(|i| BitSliceOp::Hint {
            dst: 2 + i,
            hint_idx: spec.num_hints + i,
        });
        for op in public.chain(schedule.iter().cloned()) {
            use BitSliceOp::*;
            let mut code = [0; 10];
            let (outputs, inputs) = match op {
                Hint { dst, hint_idx } => {
                    if hint_idx >= spec.num_hints + spec.public_ties {
                        return Err("hint index out of bounds".into());
                    }
                    code[..3].copy_from_slice(&[0, dst, hint_idx]);
                    (1, 0)
                }
                And { dst, a, b } => {
                    code[..4].copy_from_slice(&[1, dst, a, b]);
                    (1, 2)
                }
                Xor { dst, a, b } => {
                    code[..4].copy_from_slice(&[2, dst, a, b]);
                    (1, 2)
                }
                Not { dst, a } => {
                    code[..3].copy_from_slice(&[3, dst, a]);
                    (1, 1)
                }
                Maj3 { dst, a, b, c } => {
                    code[..5].copy_from_slice(&[4, dst, a, b, c]);
                    (1, 3)
                }
                PopCount { .. } => unreachable!("lowered above"),
                SkipAdd {
                    dst_lo,
                    dst_hi,
                    inputs,
                } => {
                    if dst_lo == dst_hi {
                        return Err("aliased SkipAdd outputs".into());
                    }
                    code[..3].copy_from_slice(&[5, dst_lo, dst_hi]);
                    code[3..].copy_from_slice(&inputs);
                    (2, 7)
                }
            };
            let dst = &code[1..1 + outputs];
            let src = &code[1 + outputs..1 + outputs + inputs];
            if dst.iter().any(|&i| i < 2 || i as usize >= planes)
                || src.iter().any(|&i| i as usize >= planes)
            {
                return Err("schedule wire out of bounds".into());
            }
            let mut level = 0;
            for &i in dst {
                level = level.max(last_write[i as usize]).max(last_read[i as usize]);
            }
            for &i in src {
                level = level.max(last_write[i as usize]);
            }
            for &i in src {
                last_read[i as usize] = last_read[i as usize].max(level + 1);
            }
            for &i in dst {
                last_write[i as usize] = level + 1;
            }
            if level == levels.len() {
                levels.push(Vec::new());
            }
            levels[level].push(code);
            let live = |j: usize| active[code[j] as usize];
            let possible = match code[0] {
                1 => live(2) && live(3),
                2 => code[2] != code[3] && (live(2) || live(3)),
                4 => {
                    [live(2), live(3), live(4)]
                        .into_iter()
                        .filter(|x| *x)
                        .count()
                        >= 2
                }
                5 => src.iter().filter(|&&i| active[i as usize]).count() >= 2,
                _ => true,
            };
            if code[0] == 5 {
                active[code[2] as usize] = src.iter().filter(|&&i| active[i as usize]).count() >= 4;
            }
            active[code[1] as usize] = possible;
        }
        // Allocate shared slots to live intermediates. The full plane is
        // written once to W for transposition. A live range which does not
        // fit still has its own place there. Never reuse a slot in the
        // same level as its last read.
        let groups = levels.len() as u32;
        let mut slots = vec![0u32; planes];
        slots[1] = 1;
        // Private CSA planes never spill into committed W. Reserve the
        // top shared slots across all tree levels and scratch reuses.
        let end = 8192 - scratch as u32;
        for (i, slot) in slots[width..].iter_mut().enumerate() {
            *slot = end + i as u32;
        }
        let mut free: Vec<_> = (2..end).rev().collect();
        let mut expire = vec![Vec::new(); levels.len() + 1];
        for (depth, level) in levels.into_iter().enumerate() {
            free.append(&mut expire[depth]);
            if data.len() + 1 + 10 * level.len() > PLAN_WORDS {
                return Err("schedule exceeds CUDA plan capacity".into());
            }
            data.push(level.len() as u32);
            for mut code in level {
                let (out, end) = match code[0] {
                    0 => (1, 2),
                    1 | 2 => (1, 4),
                    3 => (1, 3),
                    4 => (1, 5),
                    _ => (2, 10),
                };
                for i in &mut code[1 + out..end] {
                    let id = slots[*i as usize];
                    *i = if id == 0 { 8192 + *i } else { id };
                }
                for dst in &mut code[1..=out] {
                    let i = *dst as usize;
                    if i >= width {
                        *dst = slots[i] << 19; // zero physical id means cache-only
                        continue;
                    }
                    if slots[i] == 0 && last_read[i] > depth + 1 {
                        if let Some(slot) = free.pop() {
                            slots[i] = slot;
                            expire[last_read[i]].push(slot);
                        }
                    }
                    if last_read[i] > depth + 1 {
                        *dst |= slots[i] << 19;
                    }
                }
                data.extend_from_slice(&code);
            }
        }
        for i in 0..pack * width {
            if active[i % width] || mode == PrivacyMode::ZkConstantTime {
                let r = i / 256;
                data[r / 32] |= 1 << (r % 32);
            }
        }
        let pair_offset = data.len();
        // BMMA reads physical bits directly from W, so the 16 MiB
        // arena stores only the remaining virtual rows in V.
        let cone = spliff_cpu::cone::Cone::new(spec)?;
        let pairs = cone.rows.len() - width;
        if data.len() + 2 * pairs + cone.terms.len() > PLAN_WORDS {
            return Err("oversized cone".into());
        }
        data.extend_from_slice(cone.rows[width..].as_flattened());
        data.extend(cone.terms);
        let vwords = (pack * pairs).div_ceil(128) * 4;
        if (words + vwords) * columns * 4 > RING_BYTES {
            return Err("W + V exceed 16 MiB panel arena".into());
        }
        if (spec.num_hints + spec.public_ties) as usize * (pack * columns).div_ceil(32)
            > INPUT_WORDS - MAX_K / 2
        {
            return Err("input planes exceed pinned staging capacity".into());
        }
        // Append [dense exclusion mask, (base,length) pairs, Shoup powers].
        // The instruction and nonlinear-pair offsets remain unchanged.
        let hot = spliff_core::b4::OneHotPlan::new(spec, pack);
        let mut hot_count = 0;
        let hot_offset = data.len().next_multiple_of(2);
        let end = hot_offset + hot.mask.len() + 2 * hot.chunks.len() + hot.powers.len();
        if !hot.chunks.is_empty()
            && end <= PLAN_WORDS
            && hot.chunks.len() * columns <= MAX_SELECTORS
        {
            for (r, bits) in hot.mask.chunks_exact(8).enumerate() {
                if bits.iter().all(|&x| x == u32::MAX) {
                    data[r / 32] &= !(1 << (r & 31));
                }
            }
            data.resize(hot_offset, 0);
            data.extend(hot.mask);
            hot_count = hot.chunks.len() as u32;
            data.extend(hot.chunks.into_iter().flatten());
            data.extend(hot.powers);
        }
        let per = (spec.num_hints + spec.public_ties) as usize * (pack * columns / 32);
        let batch = (RING_BYTES / ((words + vwords) * columns * 4))
            .min(INPUT_WORDS / per.max(1))
            .min(64);
        Ok(Self {
            batch,
            physical: 1,
            hot_offset: hot_offset as u32,
            hot_count,
            data,
            groups,
            pair_offset: pair_offset as u32,
            pairs: pairs as u32,
            vwords: vwords as u32,
            words: words as u32,
            wires: spec.num_wires,
            pack: pack as u32,
            columns: columns as u32,
        })
    }
}
