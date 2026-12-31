//! Checked host side of the PTX ABI. No input-dependent schedule or ring mask.
use crate::driver::Result;
use spliff_core::{BitSliceOp, PrivacyMode, TableSpec};
// Panel capacity and the device key tile are independent. Both the IMMA
// swizzle and the quotient kernel address the key in 256-polynomial tiles.
pub const CAP: usize = spliff_verify::b4_folded::MAX_WIDTH;
pub const KEY_TILE_BITS: usize = 256 * 256;
pub const MAX_K: usize = 1024;
// The positive offset in fold_commitments must dominate all negative
// products. This is checked independently of the i64 accumulator width.
const _: () = assert!(MAX_K * 127 <= 131072);
pub const MAX_SELECTORS: usize = 1 << 24;
pub const RING_BYTES: usize = 2 * CAP * MAX_K / 8;
pub const KEY_WORDS: usize = spliff_core::field::B4_RANK * 2 * KEY_TILE_BITS;
pub const IMMA_KEY_WORDS: usize = 8 * 2 * KEY_TILE_BITS;
pub const CM_WORDS: usize = spliff_core::field::B4_RANK * 2 * 256;
include!("limits.rs");
pub const PLAN_WORDS: usize = 1 << 23;
pub const INPUT_WORDS: usize = RING_BYTES / 4 + MAX_K / 2;
pub use spliff_core::b4::{simd_twiddles as twiddles, TWIDDLE_WORDS};
// Replay uses two flat masks. Resident folds use the separate tensor layout.
pub use spliff_cpu::panel::PROJECTIONS;

// The two primes are literal device constants. Check the host parameters
// even when the build machine has no device compiler.
const _: () = {
    assert!(spliff_core::B4_P1 == 2_013_265_921 && spliff_core::B4_P2 == 2_130_706_433);
    assert!(spliff_core::P60 == (1u64 << 60) - 399);
    assert!(PROJECTIONS == 256 && CM_WORDS == 3072);
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Work {
    Replay(PrivacyMode),
    Binary(PrivacyMode),
    Trace,
    Resident,
}

impl Work {
    pub fn sparse(self) -> bool {
        matches!(
            self,
            Self::Replay(PrivacyMode::ZkStructuralZeroSkip)
                | Self::Binary(PrivacyMode::ZkStructuralZeroSkip)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Hash(crate::CompactHash),
    KeccakRound,
}

pub struct Plan {
    pub compiled: Option<Schedule>,
    pub work: Work,
    pub active_rings: u32,
    pub checks: u32,
    pub physical: u32,
    pub hot_offset: u32,
    pub hot_count: u32,
    pub hot_wide: u32,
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
    // Pin complete canonical encodings, including public ties, link
    // descriptors, scratch clears and the order of virtual Gram rows.
    // The application IV restrictions and unlinked permutation have
    // their own pins. A changed schedule always uses the interpreter.
    pub fn compiled(tables: &spliff_core::SrelBundle, columns: usize) -> Option<Self> {
        use crate::CompactHash::*;
        use Schedule::*;
        if !(32..=MAX_K).contains(&columns) || !columns.is_multiple_of(32) {
            return None;
        }
        let [spec] = tables.tables.as_slice() else {
            return None;
        };
        if !matches!(spec.num_wires, 20465 | 15962 | 8835 | 13809 | 102724) {
            return None;
        }
        let digest = blake3::hash(&tables.try_encode()?).to_hex();
        let (schedule, pairs): (_, usize) = match digest.as_str() {
            "a8fe6369e37c6f4dbc50d8dbe867187cf3eadc4d2350dab0b6ad84468334271c"
            | "18e2a9c0eff1b438e84eb2b3752f1f4e09c2989d888c03500342dbe55ea5e376" => {
                (Hash(Sha256), 13312)
            }
            "03cf69dae44ed847c7eb5465074d4376cf8f65c991073925bbd7ba3edafdc397"
            | "5f4d6060c4a0bc2493f71500ed59d55ed07f6dea73a41742c9b8e1ba61b9367d" => {
                (Hash(Blake3), 6912)
            }
            "a020acc5816fa06abc0acfe3616a967b9e1a22139d7d8d963cc79b03c534944e" => {
                (Hash(Simon128), 4352)
            }
            "b45113dac2f2b1e7cc6a6a09ef56b426e8e94e0707fffc0064cc873eb51b33e9" => {
                (KeccakRound, 4800)
            }
            "4f136484a1cd6c33e6d380b3da8b10796c513493e7d13fd923b3bbf84c2597fc" => {
                (Hash(Keccak), 55040)
            }
            _ => return None,
        };
        let words = (spec.num_wires as usize).div_ceil(256) * 8;
        let vwords = pairs.div_ceil(128) * 4;
        let per = (spec.num_hints + spec.public_ties) as usize * (columns / 32);
        let batch = (RING_BYTES / ((words + vwords) * columns * 4))
            .min(INPUT_WORDS / per)
            .min(64);
        (batch > 0).then_some(Self {
            compiled: Some(schedule),
            work: Work::Resident,
            active_rings: (words / 8) as u32,
            checks: 0,
            physical: 1,
            hot_offset: 0,
            hot_count: 0,
            hot_wide: 0,
            data: Vec::new(),
            groups: 0,
            pair_offset: 0,
            pairs: pairs as u32,
            vwords: vwords as u32,
            words: words as u32,
            wires: spec.num_wires,
            pack: 1,
            columns: columns as u32,
            batch,
        })
    }

    pub fn compact(hash: crate::CompactHash, columns: usize) -> Result<Self> {
        if !(32..=MAX_K).contains(&columns) || !columns.is_multiple_of(32) {
            return Err("compact column count must be a multiple of 32 up to 1024".into());
        }
        let (width, pairs) = hash.dimensions();
        let pack = spliff_core::b4::layout(width).ok_or("compact layout")?.0;
        let words = (pack * width).div_ceil(256) * 8;
        let vwords = (pack * pairs).div_ceil(128) * 4;
        let batch = (RING_BYTES / ((words + vwords) * columns * 4))
            .min(INPUT_WORDS / (hash.input_words() * pack * columns))
            .min(64);
        if batch == 0 {
            return Err("compact panel too large".into());
        }
        Ok(Self {
            compiled: None,
            work: Work::Replay(PrivacyMode::default()),
            active_rings: (words / 8) as u32,
            checks: 0,
            physical: 0,
            hot_offset: 0,
            hot_count: 0,
            hot_wide: 0,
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
        let mut p = Self::build(spec, pack, columns, Work::Replay(mode))?;
        p.check_selectors(&spec.onehot_chunks, &[], 0)?;
        Ok(p)
    }

    pub fn build(spec: &TableSpec, pack: usize, columns: usize, work: Work) -> Result<Self> {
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
        let per = (spec.num_hints + spec.public_ties) as usize * (pack * columns / 32);
        if per > INPUT_WORDS {
            return Err("input planes exceed pinned staging capacity".into());
        }
        let max_ops = (PLAN_WORDS - 64) / 10 - spec.public_ties as usize;
        if spec.forward_schedule.len() > max_ops {
            return Err("schedule exceeds CUDA plan capacity".into());
        }
        let words = (pack * width).div_ceil(256) * 8;
        let mut data = vec![0u32; 64];
        let mut levels: Vec<Vec<[u32; 10]>> = Vec::new();
        let schedule = spec.lower_popcounts().ok_or("invalid PopCount schedule")?;
        if schedule.len() > max_ops {
            return Err("lowered schedule exceeds CUDA plan capacity".into());
        }
        let scratch = match &schedule {
            std::borrow::Cow::Owned(_) => spliff_core::srel::POPCOUNT_SCRATCH,
            std::borrow::Cow::Borrowed(_) => {
                if !spec.check_schedule() {
                    return Err("invalid forward schedule".into());
                }
                0
            }
        };
        let sparse = work == Work::Replay(PrivacyMode::ZkStructuralZeroSkip);
        // Global tiles have no instructions or public wires, and all
        // their rings are potentially live regardless of the schedule.
        let planes = if schedule.is_empty() && spec.public_ties == 0 && !sparse {
            2
        } else {
            width + scratch
        };
        // A small number of scratch destinations may be overwritten
        // hundreds of thousands of times. Rotate intermediate versions
        // through private shared slots. Only the final write of each
        // physical wire has to appear in the transposed witness.
        let mut remaining = vec![0u32; planes];
        for op in &*schedule {
            use BitSliceOp::*;
            let mut mark = |id: u32| -> Result<()> {
                *remaining
                    .get_mut(id as usize)
                    .ok_or("invalid destination")? += 1;
                Ok(())
            };
            match *op {
                Hint { dst, .. }
                | And { dst, .. }
                | Xor { dst, .. }
                | Not { dst, .. }
                | Maj3 { dst, .. } => mark(dst)?,
                SkipAdd { dst_lo, dst_hi, .. } => {
                    mark(dst_lo)?;
                    mark(dst_hi)?;
                }
                PopCount { .. } => unreachable!("lowered above"),
            }
        }
        let versions = remaining
            .iter()
            .map(|n| n.saturating_sub(1) as usize)
            .sum::<usize>()
            .min(2048);
        let mut available: std::collections::VecDeque<_> =
            (planes as u32..(planes + versions) as u32).collect();
        let mut current: Vec<_> = (0..planes as u32).collect();
        let scratch = scratch + versions;
        let total = planes + versions;
        let mut last_read = vec![0usize; total];
        let mut last_write = vec![0usize; total];
        let mut active = Vec::new();
        if sparse {
            active.resize(total, false);
            active[1] = true;
        }
        // Schedule by dependency depth. Include anti-dependencies and
        // overwritten destinations. Instructions within a level are independent.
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
            // Read the old version even when an operation also writes
            // its input. Ordinary dependency tracking below orders slot
            // reuse, including when the free list is empty.
            if versions != 0 {
                for id in &mut code[1 + outputs..1 + outputs + inputs] {
                    *id = current[*id as usize];
                }
                for id in &mut code[1..=outputs] {
                    let i = *id as usize;
                    let old = current[i];
                    if old as usize >= planes {
                        available.push_back(old);
                    }
                    // Public hints are implicit and are never overwritten.
                    if remaining[i] > 0 {
                        remaining[i] -= 1;
                        if remaining[i] != 0 {
                            *id = available.pop_front().unwrap_or(*id);
                        }
                    }
                    current[i] = *id;
                }
            }
            let dst = &code[1..1 + outputs];
            let src = &code[1 + outputs..1 + outputs + inputs];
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
            if !sparse {
                continue;
            }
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
        let mut slots = vec![0u32; total];
        slots[1] = 1;
        // Private CSA planes never spill into committed W. Reserve the
        // top shared slots across all tree levels and scratch reuses.
        let end = 8192 - scratch as u32;
        for (i, slot) in slots.iter_mut().skip(width).enumerate() {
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
        let rings = words / 8;
        if sparse {
            for i in 0..pack * width {
                if active[i % width] {
                    let r = i / 256;
                    data[r / 32] |= 1 << (r % 32);
                }
            }
        } else {
            data[..rings / 32].fill(u32::MAX);
            if rings % 32 != 0 {
                data[rings / 32] = (1u32 << (rings % 32)) - 1;
            }
        }
        let pair_offset = data.len();
        // BMMA reads physical bits directly from W, so the staging
        // arena stores only the remaining virtual rows in V.
        let mut pairs = 0;
        if work != Work::Trace && !spec.constraints.is_empty() {
            let cone = spliff_cpu::cone::Cone::new(spec)?;
            pairs = cone.rows.len() - width;
            if data.len() + 2 * pairs + cone.terms.len() > PLAN_WORDS {
                return Err("oversized cone".into());
            }
            data.extend_from_slice(cone.rows[width..].as_flattened());
            data.extend(cone.terms);
        }
        let vwords = (pack * pairs).div_ceil(128) * 4;
        if words + vwords > RING_BYTES / (columns * 4) {
            return Err("W + V exceed CUDA panel arena".into());
        }
        // Append [dense exclusion mask, (base,length) pairs, Shoup powers].
        // The instruction and nonlinear-pair offsets remain unchanged.
        let mut hot = if work.sparse() {
            spliff_core::b4::OneHotPlan::new(spec, pack)
        } else {
            Default::default()
        };
        let mut hot_count = 0;
        let mut hot_wide = 0;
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
            // Decode wide selectors with a full warp. The order of these
            // disjoint contributions does not change the modular sum.
            hot.chunks.sort_unstable_by_key(|&[_, n]| n <= 256);
            hot_wide = hot.chunks.partition_point(|&[_, n]| n > 256) as u32;
            data.extend(hot.chunks.into_iter().flatten());
            data.extend(hot.powers);
        }
        let active_rings = data[..rings.div_ceil(32)]
            .iter()
            .map(|x| x.count_ones())
            .sum();
        let batch = (RING_BYTES / ((words + vwords) * columns * 4))
            .min(INPUT_WORDS / per.max(1))
            .min(64);
        Ok(Self {
            compiled: None,
            work,
            active_rings,
            checks: 0,
            batch,
            physical: 1,
            hot_offset: hot_offset as u32,
            hot_count,
            hot_wide,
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

    // Check whole logical selectors, even if the gather path splits one
    // across multiple descriptors or a dense commitment omits the gather.
    pub fn check_selectors(
        &mut self,
        chunks: &[spliff_core::OneHotChunkSpec],
        windows: &[(usize, spliff_core::OneHotChunkSpec, usize)],
        t: usize,
    ) -> Result<()> {
        if chunks.len() > (PLAN_WORDS - self.data.len()) / 3 {
            return Err("oversized CUDA selector plan".into());
        }
        for &chunk in chunks {
            let len = 1u32
                .checked_shl(chunk.log_width.into())
                .ok_or("selector width")?;
            if len > self.wires || chunk.base_wire > self.wires - len {
                return Err("selector outside row".into());
            }
            let limit = windows
                .iter()
                .filter(|&&(table, c, _)| table == t && c == chunk)
                .map(|&(_, _, limit)| limit as u32)
                .min()
                .unwrap_or(len);
            self.data.extend([chunk.base_wire, len, limit]);
        }
        self.checks += chunks.len() as u32;
        Ok(())
    }
}
