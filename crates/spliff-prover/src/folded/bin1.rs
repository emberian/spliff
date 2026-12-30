//! Host Bin1 projection. A tile shares each mask load across eight columns.
use super::*;

const COLS: usize = 8;

struct Masks {
    // [nonzero, negative] for each word, in tensor row order.
    words: Vec<[u64; 2]>,
    // Prefix counts give the bias for any partial b3 interval in O(1).
    negatives: Vec<i32>,
}

impl Masks {
    fn new(j: &TensorBin1) -> Self {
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

    // One b3 interval, transposed to make the eight popcounts independent.
    #[inline(always)]
    fn accumulate(
        &self,
        j: &TensorBin1,
        base: u64,
        words: &[[u64; COLS]],
        sums: &mut [[i64; COLS]],
    ) {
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
            let mut dots = [self.negatives[start] - self.negatives[end]; COLS];
            for (&[live, neg], row) in self.words[start..end].iter().zip(words) {
                for a in 0..COLS {
                    dots[a] += ((row[a] ^ neg) & live).count_ones() as i32;
                }
            }
            for (dst, d) in sum.iter_mut().zip(dots) {
                *dst += i64::from(sign) * i64::from(d);
            }
        }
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
        self.accumulate(j, base, words, sums);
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
        self.accumulate(j, base, words, sums);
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
            if std::is_x86_feature_detected!("popcnt") {
                return self.popcnt(j, base, words, sums);
            }
        }
        self.accumulate(j, base, words, sums);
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
                let mut words = vec![[0; COLS]; (n3 / 64).max(1)];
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
                            if n3 < 64 {
                                // A single physical word crosses several outer signs.
                                for (a, &word) in rows[0][..cols].iter().enumerate() {
                                    let mut bits = word;
                                    while bits != 0 {
                                        let x = base + u64::from(bits.trailing_zeros());
                                        for (r, sum) in sums.iter_mut().enumerate() {
                                            sum[a] += i64::from(j_entry(j, r, x));
                                        }
                                        bits &= bits - 1;
                                    }
                                }
                            } else {
                                masks.span(j, base, rows, &mut sums);
                            }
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
