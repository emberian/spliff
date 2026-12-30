//! Contract the low (token) index before allocating any dense field table.
//! A rank-one term u[high]*v[token] contributes (W^T u) v^T to the
//! first rounds' cross table. At their endpoint only u * <v,eq(r)> remains.
use crate::{
    field::*,
    freivalds_zk::Eq,
    metal::Table,
    sumcheck::{self as sc, Pair, Rounds},
    transcript::*,
};
use rayon::prelude::*;
pub fn subsets(v: &[F]) -> [F; 256] {
    let mut s = [ZERO; 256];
    for i in 1usize..256 {
        s[i] = s[i & (i - 1)] + v[i.trailing_zeros() as usize];
    }
    s
}
fn bytes(w: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), std::mem::size_of_val(w)) }
}
pub fn bitness(
    tr: &mut Tape,
    n: usize,
    w: &[u32],
    sr: &[F],
    mask: &[Pair],
    u: F,
    v: F,
) -> Check<sc::End> {
    if !tr.is_proving() {
        return sc::read(tr, ZERO, n + 2);
    }
    let sparse = !tr.options.constant_time_zk;
    let w = bytes(w);
    assert_eq!(n, 8 * w.len());
    // A 16-bit histogram contracts four rounds without materializing
    // two field elements per byte. Use one histogram per large stripe.
    let lo = eq(&sr[..4]);
    let hi = Eq::new(&sr[4..]);
    let words = w.len() / 2;
    let stripe = words.div_ceil(rayon::current_num_threads() * 2).max(65536);
    let hist = w
        .par_chunks(stripe * 2)
        .enumerate()
        .map(|(i, chunk)| {
            let mut h = vec![ZERO; 65536];
            for (j, x) in chunk.chunks_exact(2).enumerate() {
                let word = u16::from_le_bytes([x[0], x[1]]);
                // Bin zero contributes to no row of the cross table.
                if !sparse || word != 0 {
                    h[word as usize] += hi.at(i * stripe + j);
                }
            }
            h
        })
        .reduce_with(|mut a, b| {
            add(&mut a, &b);
            a
        })
        .unwrap();
    let mut g = vec![ZERO; 256];
    for (i, row) in g.chunks_exact_mut(16).enumerate() {
        for (b, &a) in hist.iter().enumerate() {
            if b >> i & 1 == 0 || (sparse && a == ZERO) {
                continue;
            }
            let mut zeros = (!b) & 65535;
            while zeros != 0 {
                row[zeros.trailing_zeros() as usize] -= a;
                zeros &= zeros - 1;
            }
        }
        for v in row {
            *v = *v * lo[i];
        }
    }
    g[1] += u * v;
    let mut rounds = Rounds::new(tr, ZERO, n + 2, mask, ZERO);
    let r = rounds.prefix(g, 16)?;
    let scale: Vec<_> = r.iter().zip(lo).map(|(&a, b)| a * b).collect();
    let (l0, l1, y0, y1) = (
        subsets(&scale),
        subsets(&scale[8..]),
        subsets(&r),
        subsets(&r[8..]),
    );
    let mut table = Table::new(words + 1);
    table.data()[..words]
        .par_iter_mut()
        .enumerate()
        .with_min_len(8192)
        .for_each(|(j, p)| {
            let a = w[2 * j] as usize;
            let b = w[2 * j + 1] as usize;
            // A zero left operand still has a nonzero right endpoint.
            *p = if sparse && a | b == 0 {
                [ZERO, -ONE]
            } else {
                [(l0[a] + l1[b]) * hi.at(j), y0[a] + y1[b] - ONE]
            };
        });
    table.data()[words] = [u * r[0], v * r[1]];
    rounds.finish(words + 1, Some(table))
}
pub struct Term {
    pub start: usize,
    pub hi: Vec<F>,
    pub lo: Vec<F>,
}
#[derive(Default)]
pub struct RoutedProjection {
    pub blocks: Vec<(usize, [F; 32])>,
    pub token: Vec<F>,
}
impl RoutedProjection {
    pub fn cross(&self, bits: &[u32], g: &mut [F], sparse: bool) {
        if self.blocks.is_empty() {
            return;
        }
        let d = self.token.len();
        let tokens = &self.token;
        let sums = self
            .blocks
            .par_iter()
            .with_min_len(64)
            .fold(
                || vec![ZERO; d * d / 8],
                |mut acc, &(start_row, ref coeff)| {
                    let start = start_row * d / 32;
                    let mut folded = [ZERO; 256];
                    for (&a, ring) in tokens.iter().zip(bits[start..].chunks_exact(8)) {
                        for (word, dst) in ring.iter().zip(folded.chunks_exact_mut(32)) {
                            if sparse {
                                let mut w = *word;
                                while w != 0 {
                                    dst[w.trailing_zeros() as usize] += a;
                                    w &= w - 1;
                                }
                            } else {
                                for (i, v) in dst.iter_mut().enumerate() {
                                    *v += a.bit(*word, i);
                                }
                            }
                        }
                    }
                    for (row, cs) in folded.chunks_exact(d).zip(coeff.chunks_exact(d / 8)) {
                        for (&v, dest) in row.iter().zip(acc.chunks_exact_mut(d / 8)) {
                            if sparse && v == ZERO {
                                continue;
                            }
                            for (x, &k) in dest.iter_mut().zip(cs) {
                                *x += v * k;
                            }
                        }
                    }
                    acc
                },
            )
            .reduce_with(|mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            });
        if let Some(sums) = sums {
            for (mut x, byte) in sums.into_iter().zip(g.chunks_exact_mut(8)) {
                for v in byte {
                    *v += x;
                    x += x;
                }
            }
        }
    }
    pub fn fold(&self, table: &mut [Pair], low: &[F]) {
        if self.blocks.is_empty() {
            return;
        }
        let d = low.len();
        let bytes: Vec<_> = low
            .chunks_exact(8)
            .map(|bits| bits.iter().rev().fold(ZERO, |a, &v| a + a + v))
            .collect();
        for &(start_row, ref coeff) in &self.blocks {
            let dst = &mut table[start_row..][..256];
            for (i, cs) in coeff.chunks_exact(d / 8).enumerate() {
                let v = sc::dot(cs, &bytes);
                for (row, &t) in dst[i..].iter_mut().step_by(256 / d).zip(&self.token) {
                    row[1] += v * t;
                }
            }
        }
    }
}
pub struct Packed {
    pub bits: Vec<u32>,
    pub live: Option<Vec<u8>>,
    pub d: usize,
    pub terms: Vec<Term>,
    pub routed_proj: RoutedProjection,
    pub spikes: Vec<(usize, F)>,
    pub projection: Vec<F>,
    pub columns: Vec<F>,
}
fn add(a: &mut [F], b: &[F]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
}
// 256 bins per byte replace a field multiply at every bit.
fn transpose(w: &[u8], d: usize, u: &[F], sparse: bool) -> Vec<F> {
    let bins = d / 8 * 256;
    let hist = u
        .par_chunks(32768)
        .zip(w.par_chunks(32768 * d / 8))
        .map(|(a, p)| {
            let mut v = vec![ZERO; bins];
            for (&x, row) in a.iter().zip(p.chunks_exact(d / 8)) {
                for (t, &b) in v.chunks_exact_mut(256).zip(row) {
                    if !sparse || b != 0 {
                        t[b as usize] += x;
                    }
                }
            }
            v
        })
        .reduce(
            || vec![ZERO; bins],
            |mut a, b| {
                add(&mut a, &b);
                a
            },
        );
    let mut out = vec![ZERO; d];
    for (a, tab) in out.chunks_mut(8).zip(hist.chunks(256)) {
        for (b, &x) in tab.iter().enumerate() {
            for (j, f) in a.iter_mut().enumerate() {
                if b >> j & 1 == 1 {
                    *f += x;
                }
            }
        }
    }
    out
}
impl Packed {
    pub fn linear(
        &mut self,
        tr: &mut Tape,
        claim: F,
        h: usize,
        mask: &[Pair],
        delta: F,
    ) -> Check<(sc::End, F)> {
        let sparse = self.live.is_none();
        let d = self.d;
        let w = bytes(&self.bits);
        let n = w.len() * 8;
        let mut g = vec![ZERO; d * d];
        for t in &self.terms {
            let u = transpose(
                &w[t.start * d / 8..][..t.hi.len() * d / 8],
                d,
                &t.hi,
                sparse,
            );
            for (a, x) in g.chunks_mut(d).zip(u) {
                for (f, &y) in a.iter_mut().zip(&t.lo) {
                    *f += x * y;
                }
            }
        }
        self.routed_proj.cross(&self.bits, &mut g, sparse);
        // Bin1 has a different coefficient at every bit within a column.
        // First contract the column axis, then take d-by-d outer products.
        let k = self.columns.len();
        let mixed: Vec<F> = (0..h / 32)
            .into_par_iter()
            .with_min_len(64)
            .flat_map_iter(|j| {
                let mut out = [ZERO; 32];
                for i in 0..k {
                    let mut b = self.bits[i * h / 32 + j];
                    if sparse {
                        while b != 0 {
                            out[b.trailing_zeros() as usize] += self.columns[i];
                            b &= b - 1;
                        }
                    } else {
                        for (l, dst) in out.iter_mut().enumerate() {
                            *dst += self.columns[i].bit(b, l);
                        }
                    }
                }
                out
            })
            .collect();
        g.par_chunks_mut(d).enumerate().for_each(|(i, row)| {
            for (a, b) in mixed.chunks_exact(d).zip(self.projection.chunks_exact(d)) {
                for (x, &y) in row.iter_mut().zip(b) {
                    *x += a[i] * y;
                }
            }
        });
        for &(i, x) in &self.spikes {
            for (j, &byte) in w[i / d * (d / 8)..][..d / 8].iter().enumerate() {
                if !sparse {
                    for l in 0..8 {
                        g[(8 * j + l) * d + i % d] += x.bit(byte.into(), l);
                    }
                    continue;
                }
                let mut b = byte;
                while b != 0 {
                    g[(8 * j + b.trailing_zeros() as usize) * d + i % d] += x;
                    b &= b - 1;
                }
            }
        }
        #[cfg(test)]
        if !tr.inject {
            assert_eq!(
                claim,
                (0..d).fold(delta.scale(1 << log(n)), |s, i| s + g[i * d + i]),
                "circuit transpose"
            );
        }
        let mut rounds = Rounds::new(tr, claim, n, mask, delta);
        let r = rounds.prefix(g, d)?;
        let bits: Vec<_> = r.chunks_exact(8).map(subsets).collect();
        let pr: Vec<_> = self
            .projection
            .chunks_exact(d)
            .map(|a| sc::dot(a, &r))
            .collect();
        let mut table = Table::new(n / d);
        let a = table.data();
        a.par_iter_mut()
            .enumerate()
            .with_min_len(4096)
            .for_each(|(i, p)| {
                let row = &self.bits[i * d / 32..][..d / 32];
                let z = if sparse && row.iter().all(|&x| x == 0) {
                    ZERO
                } else {
                    w[i * d / 8..]
                        .iter()
                        .zip(&bits)
                        .fold(ZERO, |s, (&x, b)| s + b[x as usize])
                };
                *p = [z, self.columns[i / pr.len()] * pr[i % pr.len()]];
            });
        self.routed_proj.fold(a, &r);
        for t in std::mem::take(&mut self.terms) {
            let c = sc::dot(&t.lo, &r);
            a[t.start..][..t.hi.len()]
                .par_iter_mut()
                .zip(&t.hi)
                .with_min_len(4096)
                .for_each(|(p, &x)| p[1] += x * c);
        }
        for (i, x) in std::mem::take(&mut self.spikes) {
            a[i / d][1] += x * r[i % d];
        }
        let e = rounds.finish(n / d, Some(table))?;
        let b = e.last[1];
        Ok((e, b))
    }
}

pub struct Point {
    pub r: Vec<F>,
    pub rows: Vec<F>,
    pub row_blocks: Vec<F>,
    pub cols: Vec<F>,
    pub total: F,
    pub low: Vec<F>,
    high: Vec<F>,
}
impl Point {
    // Peek only at the sumcheck messages. Batch::reduce checks the point
    // against the real transcript after computing the public target.
    pub fn read(tr: &Tape, n: usize, h: usize, lanes: usize) -> Check<Self> {
        let mut scan = tr.peek((1 + 2 * log(n)) * 24);
        let claim = scan.send(ZERO)?;
        let r = sc::read(&mut scan, claim, n)?.r;
        let low = eq(&r[..log(lanes)]);
        // Keep the full token-independent row table only within a
        // projection block. Digit folds need just random access to eq.
        let digit = lanes == crate::ntt::D;
        let width = if digit {
            lanes
        } else {
            crate::protocol::BIN1_BLOCK
        };
        let rows = eq(&r[..log(width)]);
        let row_blocks = eq(&r[log(width)..log(h)]);
        let mut high = if digit {
            vec![]
        } else {
            eq(&r[log(lanes)..log(h)])
        };
        // S[i] - 2^b S[i+b] reconstructs an entire shifted cell.
        high.push(ZERO);
        for i in (0..high.len() - 1).rev() {
            high[i] = high[i] + high[i + 1] + high[i + 1];
        }
        Ok(Self {
            rows,
            row_blocks,
            cols: eq(&r[log(h)..]),
            low,
            high,
            r,
            total: ZERO,
        })
    }
    pub fn at(&self, i: usize) -> F {
        let j = i / self.rows.len();
        self.rows[i % self.rows.len()]
            * self.row_blocks[j % self.row_blocks.len()]
            * self.cols[j / self.row_blocks.len()]
    }
    pub fn row_dot(&self, at: usize, v: &[F]) -> F {
        let w = self.rows.len();
        let pos = at % w;
        if pos + v.len() <= w {
            sc::dot(v, &self.rows[pos..pos + v.len()]) * self.row_blocks[at / w]
        } else {
            let (a, b) = v.split_at(w - pos);
            sc::dot(a, &self.rows[pos..]) * self.row_blocks[at / w] + self.row_dot(at + a.len(), b)
        }
    }
    pub fn window(&self, row: usize, bits: usize) -> F {
        self.high[row] - Self::shift(self.high[row + bits], bits)
    }
    fn shift(v: F, b: usize) -> F {
        // Cell widths are at most 31. Fold the bits crossing bit 61
        // directly, without a general field multiply by 2^b.
        debug_assert!(b <= 31);
        F(v.0.map(|x| red(((x << b) & ((1 << 61) - 1)) + (x >> (61 - b)) * 49663)))
    }
    pub fn span(&self, i: usize, b: usize) -> F {
        let h = self.high.len() - 1;
        let j = i % h;
        if j + b <= h {
            self.window(j, b) * self.cols[i / h]
        } else {
            self.high[j] * self.cols[i / h] + Self::shift(self.span(i + h - j, b - (h - j)), h - j)
        }
    }
}
