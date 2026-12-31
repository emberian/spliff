//! Structural-mode radix reduction. Rows are interchangeable only through
//! the six coefficient rounds. Restore their original positions before
//! binding any ring variable.
use super::*;
use spliff_verify::pcs::layers::PLANES;

const CODES: usize = 1 << 16;
const WIDTH: usize = 64;

struct Row {
    index: usize,
    l: E4,
    eq: E4,
    codes: [u16; WIDTH],
}

pub(super) struct Packed {
    rows: Vec<Row>,
    hist: Vec<Bucket>,
}

impl Packed {
    pub(super) fn new(digits: &[i8], linear: &Linear<'_>, high: &[E4], tau_hi: &[E4]) -> Self {
        let n = linear.shape.data;
        let zero = if linear.shape.narrow { 0xc000 } else { 0x8000 };
        let mut rows: Vec<_> = digits
            .par_chunks_exact(WIDTH * PLANES)
            .enumerate()
            .filter_map(|(i, ring)| {
                let codes = core::array::from_fn(|k| code(&ring[k * PLANES..][..PLANES]) as u16);
                if i < n && codes == [zero; WIDTH] {
                    return None;
                }
                Some(Row {
                    index: i,
                    l: if i < n {
                        high[i].mul(linear.scale)
                    } else {
                        E4::ZERO
                    },
                    eq: tau_hi[i],
                    codes,
                })
            })
            .collect();
        // A zero logical coefficient is a nonzero digit pattern. Outer
        // multilinear padding instead has eight literal zero digits. Both
        // contribute after the endpoint shift. Sum their weights separately.
        let mut missing = [E4::ZERO; 2];
        let mut live = rows.iter().peekable();
        for i in 0..n {
            if live.peek().is_some_and(|r| r.index == i) {
                live.next();
            } else {
                merge(&mut missing, [high[i], tau_hi[i]]);
            }
        }
        rows.push(Row {
            index: 0,
            l: missing[0].mul(linear.scale),
            eq: missing[1],
            codes: [zero; WIDTH],
        });
        rows.push(Row {
            index: 0,
            l: E4::ZERO,
            eq: spliff_verify::pcs::e4_sum(&tau_hi[digits.len() / (WIDTH * PLANES)..]),
            codes: [0xaaaa; WIDTH],
        });
        Self {
            rows,
            hist: Vec::new(),
        }
    }

    // Each worker accumulates a private 4 MiB table. Marginalizing its
    // two byte positions gives exactly the existing two-round prefix.
    pub(super) fn buckets(
        &mut self,
        linear: &Linear<'_>,
        low: &[E4],
        tau_lo: &[E4],
    ) -> ([Bucket; 64], Vec<Bucket>) {
        let workers = self
            .rows
            .len()
            .div_ceil(4096)
            .min(rayon::current_num_threads())
            .min(16);
        let n = linear.shape.data;
        self.hist = self
            .rows
            .par_chunks(self.rows.len().div_ceil(workers))
            .map(|rows| {
                let mut hist = vec![[E4::ZERO; 2]; CODES];
                for row in rows {
                    for (k, &id) in row.codes.iter().enumerate() {
                        let l = if row.index < n {
                            row.l.mul(low[k])
                        } else {
                            linear.pads[row.index - n][k]
                        };
                        merge(&mut hist[id as usize], [l, row.eq.mul(tau_lo[k])]);
                    }
                }
                hist
            })
            .reduce_with(|mut a, b| {
                for (dst, src) in a.iter_mut().zip(b) {
                    merge(dst, src);
                }
                a
            })
            .unwrap();
        let mut quads = vec![[E4::ZERO; 2]; 512];
        for (k, &w) in self.hist.iter().enumerate() {
            merge(&mut quads[k & 255], w);
            merge(&mut quads[256 + (k >> 8)], w);
        }
        (marginalize(&quads), quads)
    }

    pub(super) fn third(&self, table: &[E4; 256], fs: &[(E4, E4, E4); 6]) -> Grid {
        self.hist
            .par_chunks(1024)
            .enumerate()
            .map(|(j, chunk)| {
                let mut grid = Grid::default();
                for (i, &[l, eq]) in chunk.iter().enumerate() {
                    if l == E4::ZERO && eq == E4::ZERO {
                        continue;
                    }
                    let k = j * 1024 + i;
                    let mut w = table[k & 255];
                    let step = table[k >> 8].sub(w);
                    for (dst, &(s, a, b)) in grid.iter_mut().zip(fs) {
                        *dst = dst
                            .add(l.mul(s).mul(w))
                            .add(eq.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
                        w = w.add(step);
                    }
                }
                grid
            })
            .reduce(Grid::default, plus)
    }

    pub(super) fn coefficients(
        self,
        table: &[E4; 256],
        linear: &Linear<'_>,
        v: &Vanish,
        high: &[E4],
        tau_hi: &[E4],
        mut low: Vec<E4>,
        mut tau_lo: Vec<E4>,
        mask: &mut Mask<'_>,
        tr: &mut Transcript,
        sink: &mut E4Sink,
    ) -> Option<Vec<Item>> {
        let (scale, a, b) = factors(v, &mask.r);
        let x = mask.r[2];
        let bound: Vec<_> = (0..CODES)
            .map(|k| lerp(table[k & 255], table[k >> 8], x))
            .collect();
        // Only W varies independently across all coefficients. Keep L
        // and eq factored, with the small pad bank as the exception.
        // Read the first round straight from the table. Materialize
        // at most half a ring of E4 values after its challenge is known.
        let mut values: Vec<[E4; WIDTH / 2]> = Vec::new();
        let n = linear.shape.data;
        let mut pads = linear.pads.clone();
        for k in &mut low {
            *k = k.mul(scale);
        }
        for k in pads.as_flattened_mut() {
            *k = k.mul(scale);
        }
        let mut width = WIDTH;
        while width > 1 {
            let mut eq = [E4::ZERO; WIDTH / 2];
            for j in 0..width / 2 {
                eq[j] = tau_lo[2 * j].add(tau_lo[2 * j + 1]);
            }
            let poly = self
                .rows
                .par_chunks(128)
                .enumerate()
                .map(|(block, rows)| {
                    let mut poly = Terms::default();
                    for (offset, row) in rows.iter().enumerate() {
                        let at = |i: usize| {
                            if width == WIDTH {
                                bound[row.codes[i] as usize]
                            } else {
                                values[128 * block + offset][i]
                            }
                        };
                        for j in 0..width / 2 {
                            let i = j * 2;
                            let l = if row.index < n {
                                [row.l.mul(low[i]), row.l.mul(low[i + 1])]
                            } else {
                                let pad = &pads[row.index - n];
                                [pad[i], pad[i + 1]]
                            };
                            poly.add_pair([at(i), at(i + 1)], l, row.eq.mul(eq[j]), b != E4::ZERO);
                        }
                    }
                    poly
                })
                .reduce(Terms::default, Terms::merge);
            let grid = poly.grid(a, b, v.tau[mask.r.len()]);
            let x = mask.send(tr, sink, grid)?;
            let bind = |w: &mut [E4]| {
                for j in 0..width / 2 {
                    w[j] = lerp(w[2 * j], w[2 * j + 1], x);
                }
            };
            if width == WIDTH {
                values = self
                    .rows
                    .par_iter()
                    .map(|row| {
                        core::array::from_fn(|j| {
                            let at = |i: usize| bound[row.codes[i] as usize];
                            lerp(at(2 * j), at(2 * j + 1), x)
                        })
                    })
                    .collect();
            } else {
                values.par_iter_mut().for_each(|w| bind(w));
            }
            bind(&mut low);
            bind(&mut tau_lo);
            for pad in &mut pads {
                bind(pad);
            }
            width /= 2;
        }
        let end = self.rows.len() - 2;
        let zero = values[end][0];
        let pad = values[end + 1][0];
        let coeff = low[0].mul(linear.scale);
        let mut items: Vec<_> = tau_hi
            .par_iter()
            .enumerate()
            .map(|(i, &t)| Item {
                l: if i < n {
                    high[i].mul(coeff)
                } else {
                    pads.get(i - n).map_or(E4::ZERO, |row| row[0])
                },
                w: if i < n { zero } else { pad },
                eq: t.mul(tau_lo[0]),
            })
            .collect();
        for (r, w) in self.rows[..end].iter().zip(&values) {
            items[r.index].w = w[0];
        }
        Some(items)
    }
}
