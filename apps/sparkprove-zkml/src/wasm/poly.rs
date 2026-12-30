//! Matrix-vector products over K = F_q[X]/(X^8 - omega).
//! Products before reduction have degree at most 14. Evaluate at -7..7,
//! accumulate each point across rings, then interpolate only the outputs.
use super::q36::{mul, red, reduce, OMEGA, Q};
use super::stream;

const POINTS: usize = 15;
type Poly = [u64; 8];

fn eval(a: Poly) -> [u64; POINTS] {
    // Even and odd parts each fit in 56 bits for |x| <= 7.
    let mut y = [0; POINTS];
    y[7] = a[0];
    for i in 1..=7 {
        let x = i as u64;
        let t = x * x;
        let even = a[0] + t * (a[2] + t * (a[4] + t * a[6]));
        let odd = x * (a[1] + t * (a[3] + t * (a[5] + t * a[7])));
        y[7 + i] = reduce(even + odd);
        y[7 - i] = reduce((Q << 20) + even - odd);
    }
    y
}

// Lagrange basis polynomials, already reduced by X^8 = omega.
fn basis() -> &'static [Poly; POINTS] {
    static BASIS: std::sync::OnceLock<[Poly; POINTS]> = std::sync::OnceLock::new();
    BASIS.get_or_init(|| {
        std::array::from_fn(|i| {
            let mut p = [0; POINTS + 1];
            p[0] = 1;
            let mut den = 1;
            for j in 0..POINTS {
                if i == j {
                    continue;
                }
                let neg_x = red(Q + 7 - j as u64);
                for k in (1..POINTS).rev() {
                    p[k] = red(p[k - 1] + mul(neg_x, p[k]));
                }
                p[0] = mul(p[0], neg_x);
                den = mul(den, red(Q + i as u64 - j as u64));
            }
            let mut inv = 1;
            for bit in (0..36).rev() {
                inv = mul(inv, inv);
                if ((Q - 2) >> bit) & 1 == 1 {
                    inv = mul(inv, den);
                }
            }
            assert_eq!(mul(inv, den), 1);
            std::array::from_fn(|k| mul(inv, red(p[k] + mul(OMEGA, p[k + 8]))))
        })
    })
}

#[derive(Default)]
pub struct Matrix {
    // [slot][rank][point][ring], contiguous for the long dot products.
    data: Vec<u64>,
    rings: usize,
    rank: usize,
}
impl Matrix {
    pub fn ensure(&mut self, id: usize, n: usize, rank: usize) {
        basis();
        if self.rings >= n {
            return;
        }
        let mut data = vec![0; 8 * rank * POINTS * n];
        if self.rings != 0 {
            assert_eq!(self.rank, rank);
            for (out, src) in data
                .chunks_exact_mut(n)
                .zip(self.data.chunks_exact(self.rings))
            {
                out[..self.rings].copy_from_slice(src);
            }
        }
        // Transpose small tiles to keep setup writes local.
        const TILE: usize = 32;
        let mut tile = vec![[0; POINTS]; TILE * rank * 8];
        let mut start = self.rings;
        let mut pos = 0;
        stream::expand(id, rank, start, n, |a| {
            let r = pos / (rank * 8);
            let k = (pos / 8) % rank;
            let s = pos % 8;
            tile[(s * rank + k) * TILE + r] = eval(a);
            pos += 1;
            let rows = TILE.min(n - start);
            if pos == rows * rank * 8 {
                for (v, dst) in tile
                    .chunks_exact(TILE)
                    .zip(data.chunks_exact_mut(POINTS * n))
                {
                    for (j, column) in dst.chunks_exact_mut(n).enumerate() {
                        for (x, a) in column[start..start + rows].iter_mut().zip(v) {
                            *x = a[j];
                        }
                    }
                }
                start += rows;
                pos = 0;
            }
        });
        assert_eq!(start, n);
        *self = Self {
            data,
            rings: n,
            rank,
        };
    }

    // Each coordinate of a bridge row has the same multiplier. A terminal
    // response instead supplies eight different polynomials per ring.
    pub fn apply(
        &self,
        n: usize,
        shared: bool,
        weight: impl Fn(usize, usize) -> Poly,
    ) -> Vec<Poly> {
        assert!(n <= self.rings);
        let mut weights = vec![[0; 2]; n * POINTS];
        let mut out = vec![[0; 8]; self.rank * 8];
        for (s, slot) in self
            .data
            .chunks_exact(self.rings * POINTS * self.rank)
            .enumerate()
        {
            if !shared || s == 0 {
                for r in 0..n {
                    for (dst, v) in weights.chunks_exact_mut(n).zip(eval(weight(r, s))) {
                        dst[r] = [(v & 0x3ffff) as u32, (v >> 18) as u32];
                    }
                }
            }
            for (k, row) in slot.chunks_exact(self.rings * POINTS).enumerate() {
                let dst = &mut out[8 * k + s];
                for ((a, w), b) in row
                    .chunks_exact(self.rings)
                    .zip(weights.chunks_exact(n))
                    .zip(basis())
                {
                    let mut v = 0;
                    // At most 1024 * (2^36 - 1) * (2^18 - 1) per limb.
                    for (xs, ys) in a[..n].chunks(1024).zip(w.chunks(1024)) {
                        let mut lo = 0;
                        let mut hi = 0;
                        let mut x = xs.chunks_exact(4);
                        let mut y = ys.chunks_exact(4);
                        for (a, b) in x.by_ref().zip(y.by_ref()) {
                            for j in 0..4 {
                                lo += a[j] * u64::from(b[j][0]);
                                hi += a[j] * u64::from(b[j][1]);
                            }
                        }
                        for (&x, &[l, h]) in x.remainder().iter().zip(y.remainder()) {
                            lo += x * u64::from(l);
                            hi += x * u64::from(h);
                        }
                        v = red(v + reduce(reduce(lo) + (reduce(hi) << 18)));
                    }
                    for j in 0..8 {
                        dst[j] = red(dst[j] + mul(b[j], v));
                    }
                }
            }
        }
        out
    }
}
