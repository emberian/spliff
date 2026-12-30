//! Integer fold and Gram kernels shared by the packed and explicit witnesses.
use rayon::prelude::*;
use spliff_core::srel::SparseRow;
use spliff_verify::links::fold::{Row, TAU};

#[inline(always)]
fn swap<const D: usize>(x: &mut [u64], mask: u64) {
    for pair in x.chunks_exact_mut(2 * D) {
        let (lo, hi) = pair.split_at_mut(D);
        for (a, b) in lo.iter_mut().zip(hi) {
            let t = ((*a >> D) ^ *b) & mask;
            *a ^= t << D;
            *b ^= t;
        }
    }
}

pub(crate) fn transpose(x: &mut [u64; 64]) {
    swap::<32>(x, 0x0000_0000_ffff_ffff);
    swap::<16>(x, 0x0000_ffff_0000_ffff);
    swap::<8>(x, 0x00ff_00ff_00ff_00ff);
    swap::<4>(x, 0x0f0f_0f0f_0f0f_0f0f);
    swap::<2>(x, 0x3333_3333_3333_3333);
    swap::<1>(x, 0x5555_5555_5555_5555);
}

// 18 KiB of destinations plus one 9 KiB lookup table.
pub(crate) const TILE: usize = 512;

pub(crate) struct FoldTable([Row; 256]);

impl FoldTable {
    pub(crate) fn build(alpha: &[Row]) -> Vec<Self> {
        alpha
            .chunks(8)
            .map(|coins| {
                let mut table = [[0; TAU]; 256];
                for (b, coin) in coins.iter().enumerate() {
                    let step = 1 << b;
                    let (lo, hi) = table.split_at_mut(step);
                    for (from, to) in lo.iter().zip(hi) {
                        for j in 0..TAU {
                            to[j] = from[j] + coin[j];
                        }
                    }
                }
                Self(table)
            })
            .collect()
    }

    #[inline(always)]
    fn add(&self, dst: &mut Row, mask: u8) {
        let src = &self.0[mask as usize];
        for j in 0..TAU {
            dst[j] += src[j];
        }
    }

    // Eight parallel 8x8 transposes. Byte i of x[j] is now the column
    // mask for wire 8*i+j. No carry crosses a byte boundary.
    #[inline]
    pub(crate) fn packed(&self, dst: &mut [Row], mut x: [u64; 8]) {
        swap::<4>(&mut x, 0x0f0f_0f0f_0f0f_0f0f);
        swap::<2>(&mut x, 0x3333_3333_3333_3333);
        swap::<1>(&mut x, 0x5555_5555_5555_5555);
        for (i, group) in dst.chunks_mut(8).enumerate() {
            for (row, &masks) in group.iter_mut().zip(&x) {
                self.add(row, (masks >> (8 * i)) as u8);
            }
        }
    }

    pub(crate) fn columns(&self, dst: &mut [Row], cols: &[Vec<u64>], start: usize) {
        debug_assert!(start.is_multiple_of(64));
        for (i, rows) in dst.chunks_mut(64).enumerate() {
            let mut x = [0; 8];
            for (word, col) in x.iter_mut().zip(cols) {
                *word = col[start / 64 + i];
            }
            self.packed(rows, x);
        }
    }
}

/// Append physical and virtual bits in visit_v order. A panel can begin
/// anywhere in a word, including directly after an odd number of gates.
pub(crate) struct GramColumn {
    pub(crate) words: Vec<u64>,
    len: usize,
}

impl GramColumn {
    pub(crate) fn new(bits: usize) -> Self {
        Self {
            words: vec![0; bits.div_ceil(64)],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, value: u64, n: usize) {
        let (i, shift) = (self.len / 64, self.len % 64);
        self.words[i] |= value << shift;
        if shift + n > 64 {
            self.words[i + 1] = value >> (64 - shift);
        }
        self.len += n;
    }

    pub(crate) fn physical(&mut self, words: &[u64], nw: usize, partial: bool) -> Option<()> {
        if !partial {
            let full = nw / 64;
            if self.len % 64 == 0 {
                self.words[self.len / 64..][..full].copy_from_slice(&words[..full]);
                self.len += full * 64;
            } else {
                for &word in &words[..full] {
                    self.push(word, 64);
                }
            }
            if nw % 64 != 0 {
                self.push(words[full] & ((1 << (nw % 64)) - 1), nw % 64);
            }
            return Some(());
        }

        // Dilate the low 32 bits into even positions. With active=1
        // the odd bits are their complements. Inactive wires must be zero.
        const EVEN: u64 = 0x5555_5555_5555_5555;
        let active = (words[0] >> 1) & 1;
        let mut any_set = 0;
        for (i, &word) in words.iter().enumerate() {
            let n = (nw - 64 * i).min(64);
            let word = word & (u64::MAX >> (64 - n));
            any_set |= word;
            for j in (0..n).step_by(32) {
                let mut x = (word >> j) & 0xffff_ffff;
                x = (x | x << 16) & 0x0000_ffff_0000_ffff;
                x = (x | x << 8) & 0x00ff_00ff_00ff_00ff;
                x = (x | x << 4) & 0x0f0f_0f0f_0f0f_0f0f;
                x = (x | x << 2) & 0x3333_3333_3333_3333;
                x = (x | x << 1) & EVEN;
                let bits = 2 * (n - j).min(32);
                let pair = x | ((x ^ (active * EVEN)) << 1);
                self.push(pair & (u64::MAX >> (64 - bits)), bits);
            }
        }
        (active != 0 || any_set == 0).then_some(())
    }
}

/// Compute a Boolean linear form on 64 columns at once. The common
/// half/full adder form is Boolean exactly when the carry matches.
fn boolean_form(g: &SparseRow, planes: &[u64]) -> Option<u64> {
    let at = |i: u32| planes[i as usize];
    if let Some(i) = g.product_output() {
        return Some(at(i));
    }
    let mut terms = g.coefficients();
    if matches!(terms.len(), 3 | 4) {
        let adder = match (terms.next()?, terms.next()?, terms.next()?, terms.next()) {
            ((a, 1), (b, 1), (d, -2), None) => Some((at(a), at(b), 0, at(d))),
            ((a, 1), (b, 1), (c, 1), Some((d, -2))) => Some((at(a), at(b), at(c), at(d))),
            _ => None,
        };
        if let Some((a, b, c, d)) = adder {
            return ((a & b) ^ ((a ^ b) & c) == d).then_some(a ^ b ^ c);
        }
    }

    signed_bits(g.coefficients(), planes)
}

fn signed_bits(terms: impl Iterator<Item = (u32, i64)> + Clone, planes: &[u64]) -> Option<u64> {
    // Work modulo a power of two strictly greater than norm+1. No
    // negative value in the possible range can alias either 0 or 1.
    let norm = terms.clone().map(|(_, c)| c.unsigned_abs()).sum::<u64>();
    let bits = (norm + 1).ilog2() as usize + 1;
    let mut sum = [0u64; 64];
    for (i, c) in terms {
        let mut magnitude = c.unsigned_abs();
        while magnitude != 0 {
            let shift = magnitude.trailing_zeros() as usize;
            magnitude &= magnitude - 1;
            let mut carry = planes[i as usize];
            for digit in &mut sum[shift..bits] {
                let old = *digit;
                *digit ^= carry;
                carry &= if c < 0 { !old } else { old };
            }
        }
    }
    sum[1..bits].iter().all(|&v| v == 0).then_some(sum[0])
}

/// Test the complete signed equation in all 64 rows, including the
/// zero-filled lanes of the last word. A Boolean one also fails.
pub(crate) fn linear_zero(g: &SparseRow, planes: &[u64]) -> bool {
    debug_assert!(g.is_linear());
    signed_bits(g.coefficients(), planes) == Some(0)
}

#[test]
fn weighted_zero_checks_each_lane() {
    let x = 0xaaaa_aaaa_aaaa_aaaa;
    let y = 0xcccc_cccc_cccc_cccc;
    let row = SparseRow::weighted([(0, 1, 39), (1, 1, 39), (2, -1, 39), (3, -2, 39)]);
    let mut planes = [x, y, x ^ y, x & y];
    assert!(linear_zero(&row, &planes));
    for lane in 0..64 {
        planes[3] ^= 1 << lane;
        assert!(!linear_zero(&row, &planes));
        planes[3] ^= 1 << lane;
        assert!(!linear_zero(&SparseRow::linear(vec![(0, 1)]), &[1 << lane]));
    }
}

/// Check the exact signed forms before emitting any plane to Gram.
pub(crate) fn virtual_bits(g: &SparseRow, planes: &[u64], mut emit: impl FnMut(u64)) -> Option<()> {
    if let Some(product) = g.bilinear() {
        for form in product.cone_forms() {
            emit(signed_bits(form, planes)?);
        }
    } else {
        let f = boolean_form(g, planes)?;
        emit(f);
        if let Some((a, b)) = g.mul_pair {
            let (x, y) = (planes[a as usize], planes[b as usize]);
            (x & y == f).then_some(())?;
            emit(x ^ y);
        }
    }
    Some(())
}

// Four columns from each side stay live across all sixteen products.
// Only the final tile can be short. Its spare lanes are discarded.
fn gram_tile(a: &[Vec<u64>], b: &[Vec<u64>]) -> [[u64; 4]; 4] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("popcnt") {
        // SAFETY: the entire tile runs under the detected instruction set.
        return unsafe { gram_popcnt(a, b) };
    }
    gram_portable(a, b)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "popcnt")]
unsafe fn gram_popcnt(a: &[Vec<u64>], b: &[Vec<u64>]) -> [[u64; 4]; 4] {
    gram_portable(a, b)
}

#[inline(always)]
fn gram_portable(a: &[Vec<u64>], b: &[Vec<u64>]) -> [[u64; 4]; 4] {
    let n = a[0].len();
    let x: [_; 4] = core::array::from_fn(|i| &a[i.min(a.len() - 1)][..n]);
    let y: [_; 4] = core::array::from_fn(|i| &b[i.min(b.len() - 1)][..n]);
    let mut sums = [[0; 4]; 4];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let start = {
        use core::arch::aarch64::*;
        // Each pairwise byte count adds at most 16 to each u16 lane.
        // Reduce after 4095 vectors, before any lane could reach 65536.
        const BATCH: usize = 4095;
        let x = x.map(|col| col.as_chunks::<2>().0);
        let y = y.map(|col| col.as_chunks::<2>().0);
        // SAFETY: NEON is enabled. Every load reads a complete [u64; 2].
        unsafe {
            for first in (0..n / 2).step_by(BATCH) {
                let mut acc = [[vdupq_n_u16(0); 4]; 4];
                for k in first..(first + BATCH).min(n / 2) {
                    let u = x.map(|col| vld1q_u64(col[k].as_ptr()));
                    let v = y.map(|col| vld1q_u64(col[k].as_ptr()));
                    for i in 0..4 {
                        for j in 0..4 {
                            let bits = vreinterpretq_u8_u64(vandq_u64(u[i], v[j]));
                            acc[i][j] = vpadalq_u8(acc[i][j], vcntq_u8(bits));
                        }
                    }
                }
                for i in 0..4 {
                    for j in 0..4 {
                        sums[i][j] += u64::from(vaddlvq_u16(acc[i][j]));
                    }
                }
            }
        }
        n & !1
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let start = 0;
    for k in start..n {
        let u = x.map(|col| col[k]);
        let v = y.map(|col| col[k]);
        for i in 0..4 {
            for j in 0..4 {
                sums[i][j] += u64::from((u[i] & v[j]).count_ones());
            }
        }
    }
    sums
}

pub(crate) fn gram(cols: &[Vec<u64>]) -> Vec<u64> {
    cols.par_chunks(4)
        .enumerate()
        .flat_map_iter(|(block, a)| {
            let first = 4 * block;
            let mut rows: [_; 4] = core::array::from_fn(|i| Vec::with_capacity(first + i + 1));
            for (j, b) in cols[..first + a.len()].chunks(4).enumerate() {
                let tile = gram_tile(a, b);
                for i in 0..a.len() {
                    let take = if block == j { i + 1 } else { 4 };
                    rows[i].extend_from_slice(&tile[i][..take]);
                }
            }
            rows.into_iter().flatten()
        })
        .collect()
}
