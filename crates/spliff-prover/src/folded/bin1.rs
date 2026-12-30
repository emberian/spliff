//! Host Bin1 projection. A tile shares each mask load across eight columns.
use super::*;

const COLS: usize = 8;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::binary::projection_counts_neon as counts;

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn counts(row: &[u64; COLS], live: u64, neg: u64) -> [i32; COLS] {
    row.map(|word| ((word ^ neg) & live).count_ones() as i32)
}

#[inline(always)]
fn totals(
    words: &[[u64; COLS]],
    masks: &[[u64; 2]],
    count: impl Fn(&[u64; COLS], u64, u64) -> [i32; COLS],
) -> [i32; COLS] {
    let mut dots = [0; COLS];
    for (&[live, neg], row) in masks.iter().zip(words) {
        for (dot, v) in dots.iter_mut().zip(count(row, live, neg)) {
            *dot += v;
        }
    }
    dots
}

struct Masks {
    // [nonzero, negative] for each word, in tensor row order.
    words: Vec<[u64; 2]>,
    // Prefix counts give the bias for any partial b3 interval in O(1).
    negatives: Vec<i32>,
}

impl Masks {
    fn new(j: &TensorBin1) -> Self {
        if j.l3 < 6 {
            let words =
                j.b3.chunks_exact(1 << j.l3)
                    .map(|row| {
                        let mut live = 0u64;
                        let mut neg = 0u64;
                        for (i, &v) in row.iter().enumerate() {
                            live |= u64::from(v != 0) << i;
                            neg |= u64::from(v < 0) << i;
                        }
                        [live, neg]
                    })
                    .collect();
            return Self {
                words,
                negatives: Vec::new(),
            };
        }
        let mut words = bin1_masks(j);
        let mut negatives = Vec::with_capacity(words.len() + 1);
        let mut count = 0;
        negatives.push(0);
        for [pos, neg] in &mut words {
            *pos |= *neg;
            count += neg.count_ones() as i32;
            negatives.push(count);
        }
        Self { words, negatives }
    }

    // A word spans several outer signs. Assemble the public masks once
    // for all eight columns, including columns whose word is zero.
    #[inline(always)]
    fn short_span(
        &self,
        j: &TensorBin1,
        base: u64,
        row: &[u64; COLS],
        sums: &mut [[i64; COLS]],
        count: impl Fn(&[[u64; COLS]], &[[u64; 2]]) -> [i32; COLS],
    ) {
        for (r, (sum, &[active, minus])) in sums.iter_mut().zip(&self.words).enumerate() {
            let mut live = 0u64;
            let mut neg = 0u64;
            for shift in (0..64).step_by(1 << j.l3) {
                let x = base as usize + shift;
                let hi = x >> (j.l2 + j.l3);
                let mid = (x >> j.l3) & ((1 << j.l2) - 1);
                let sign = j.s1[(r << j.l1) + hi] * j.s2[(r << j.l2) + mid];
                if sign != 0 {
                    live |= active << shift;
                    let negative = if sign < 0 { active ^ minus } else { minus };
                    neg |= negative << shift;
                }
            }
            let bias = neg.count_ones() as i32;
            let dots = count(core::slice::from_ref(row), &[[live, neg]]);
            for (dst, v) in sum.iter_mut().zip(dots) {
                *dst += i64::from(v - bias);
            }
        }
    }

    // One b3 interval, transposed to make the eight popcounts independent.
    #[inline(always)]
    fn accumulate(
        &self,
        j: &TensorBin1,
        base: u64,
        words: &[[u64; COLS]],
        sums: &mut [[i64; COLS]],
        count: impl Fn(&[[u64; COLS]], &[[u64; 2]]) -> [i32; COLS],
    ) {
        if j.l3 < 6 {
            return self.short_span(j, base, &words[0], sums, count);
        }
        let i1 = (base >> (j.l2 + j.l3)) as usize;
        let i2 = (base >> j.l3) as usize & ((1 << j.l2) - 1);
        let i3 = base as usize & ((1 << j.l3) - 1);
        for (r, sum) in sums.iter_mut().enumerate() {
            let sign = j.s1[(r << j.l1) + i1] * j.s2[(r << j.l2) + i2];
            if sign == 0 {
                continue;
            }
            let start = ((r << j.l3) + i3) / 64;
            let end = start + words.len();
            let bias = self.negatives[end] - self.negatives[start];
            let dots = count(words, &self.words[start..end]);
            for (dst, d) in sum.iter_mut().zip(dots) {
                *dst += i64::from(sign) * i64::from(d - bias);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn avx2(
        &self,
        j: &TensorBin1,
        base: u64,
        words: &[[u64; COLS]],
        sums: &mut [[i64; COLS]],
    ) {
        self.accumulate(j, base, words, sums, |rows, masks| {
            // SAFETY: this kernel requires AVX2.
            unsafe { crate::binary::projection_counts_avx2(rows, masks) }
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "popcnt")]
    unsafe fn popcnt(
        &self,
        j: &TensorBin1,
        base: u64,
        words: &[[u64; COLS]],
        sums: &mut [[i64; COLS]],
    ) {
        self.accumulate(j, base, words, sums, |rows, masks| {
            totals(rows, masks, |row, live, neg| {
                row.map(|word| std::arch::x86_64::_popcnt64(((word ^ neg) & live) as i64))
            })
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512vpopcntdq")]
    unsafe fn vector(
        &self,
        j: &TensorBin1,
        base: u64,
        words: &[[u64; COLS]],
        sums: &mut [[i64; COLS]],
    ) {
        self.accumulate(j, base, words, sums, |rows, masks| {
            totals(rows, masks, |row, live, neg| {
                // SAFETY: this kernel requires the same two CPU features.
                unsafe { crate::binary::projection_counts(row, live, neg) }
            })
        });
    }

    fn span(&self, j: &TensorBin1, base: u64, words: &[[u64; COLS]], sums: &mut [[i64; COLS]]) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the selected implementation requires only the detected features.
        unsafe {
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512vpopcntdq")
            {
                return self.vector(j, base, words, sums);
            }
            if std::is_x86_feature_detected!("avx2") {
                return self.avx2(j, base, words, sums);
            }
            if std::is_x86_feature_detected!("popcnt") {
                return self.popcnt(j, base, words, sums);
            }
        }
        self.accumulate(j, base, words, sums, |rows, masks| {
            totals(rows, masks, counts)
        });
    }
}

impl PackedWitness<'_> {
    pub(super) fn compute_y(&self, j: &TensorBin1) -> Option<Vec<i32>> {
        let n3 = 1usize << j.l3;
        let masks = Masks::new(j);
        let mut out = vec![0; self.fl.k * BIN1_R];
        out.par_chunks_mut(COLS * BIN1_R)
            .enumerate()
            .try_for_each(|(tile, dst)| {
                let cols = dst.len() / BIN1_R;
                let mut sums = vec![[0i64; COLS]; BIN1_R];
                let mut words = Zeroizing::new(vec![[0; COLS]; (n3 / 64).max(1)]);
                for t in 0..self.tables.len() {
                    let wr = self.fl.w_rings[t];
                    for p in 0..self.fl.p_cnt[t] {
                        let mut base = self.fl.j_base(t, p);
                        let mut first = 0;
                        while first < wr {
                            let i3 = base as usize & (n3 - 1);
                            let span = ((n3 - i3) / 64).max(1).min(wr - first);
                            let rows = &mut words[..span];
                            for a in 0..cols {
                                let col = self.row_words(t, p, tile * COLS + a);
                                for (row, &word) in rows.iter_mut().zip(&col[first..]) {
                                    row[a] = word;
                                }
                            }
                            masks.span(j, base, rows, &mut sums);
                            base += (span * 64) as u64;
                            first += span;
                        }
                    }
                }
                for (a, col) in dst.chunks_exact_mut(BIN1_R).enumerate() {
                    for (v, sum) in col.iter_mut().zip(&sums) {
                        *v = i32::try_from(sum[a]).ok()?;
                    }
                }
                Some(())
            })?;
        Some(out)
    }
}
