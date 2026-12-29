//! Shared Ajtai matrix in the NTT basis of F_p[X]/(X^256+1).
//! The last sixteen rings of each column are independent short blinders.
use crate::{
    field::*,
    gaussian::{Masks, Width},
    transcript::*,
};
use rayon::prelude::*;
pub const D: usize = 256;
pub const RANK: usize = 7;
pub const C: usize = D * RANK;
// Two blind rings per output, rounded up for the four-plane root layout.
pub const BLIND: usize = (2 * RANK).next_multiple_of(4) * D;
pub type Image = Vec<u64>;
pub fn pad(n: usize) -> usize {
    n.next_multiple_of(D)
}
pub fn hide(a: &mut Vec<i64>) {
    let n = a.len();
    a.resize(n + BLIND, 0);
    Masks::new().fill_discrete_gaussian(&mut a[n..], Width::BASE);
}
pub fn twiddles() -> &'static [u64; D] {
    static Z: std::sync::OnceLock<[u64; D]> = std::sync::OnceLock::new();
    Z.get_or_init(|| {
        let w = (2..)
            .map(|i| pow(i, (P - 1) / 512))
            .find(|&v| pow(v, 256) == P - 1)
            .unwrap();
        std::array::from_fn(|i| pow(w, (i as u8).reverse_bits().into()))
    })
}
pub fn ntt(x: &[i64]) -> [u64; D] {
    let mut a = std::array::from_fn(|i| signed(x[i]));
    let z = twiddles();
    for k in 0..8 {
        let d = 128 >> k;
        for (j, pair) in a.chunks_exact_mut(2 * d).enumerate() {
            let w = z[(1 << k) + j];
            for t in 0..d {
                let v = mul(w, pair[t + d]);
                let u = pair[t];
                pair[t] = red(u + v);
                pair[t + d] = red(u + P - v);
            }
        }
    }
    a
}
fn transpose(a: &mut [F]) {
    let z = twiddles();
    for k in (0..8).rev() {
        let d = 128 >> k;
        for (j, pair) in a.chunks_exact_mut(2 * d).enumerate() {
            let w = z[(1 << k) + j];
            for t in 0..d {
                let (u, v) = (pair[t], pair[t + d]);
                pair[t] = u + v;
                pair[t + d] = (u - v).scale(w);
            }
        }
    }
}
// Expand equal-sized stripes independently. Domain-separate each one so
// rejection of a noncanonical sample can never consume the next stripe.
fn matrix(seed: &[u8; 32], n: usize) -> Vec<u64> {
    let mut out = vec![0; n];
    out.par_chunks_mut(8192).enumerate().for_each(|(i, dst)| {
        let child = blake3::keyed_hash(seed, &(i as u64).to_le_bytes());
        let mut rng = Coins::new(child.as_bytes());
        for v in dst {
            *v = rng.base();
        }
    });
    out
}
pub struct Key {
    pub n: usize,
    pub a: Vec<u64>,
}
impl Key {
    pub fn new(label: &str, n: usize) -> Self {
        assert_eq!(n % D, 0);
        let mut h = blake3::Hasher::new_derive_key("sparkprove/ajtai7/61/v3");
        h.update(label.as_bytes());
        h.update(&(n as u64).to_le_bytes());
        let a = matrix(h.finalize().as_bytes(), n * RANK);
        Self { n, a }
    }
    pub fn commit(&self, x: &[i64]) -> Image {
        self.commit_digits(x, false)
    }
    pub fn commit_digits(&self, x: &[i64], sparse: bool) -> Image {
        assert_eq!(self.n, x.len());
        let mut out = vec![0; C];
        for (m, s) in self.a.chunks_exact(C).zip(x.chunks_exact(D)) {
            if sparse && s.iter().all(|&x| x == 0) {
                continue;
            }
            let v = ntt(s);
            for j in 0..C {
                out[j] = red(out[j] + mul(v[j % D], m[j]));
            }
        }
        out
    }
    // Transpose the actual commitment, including the short blind, into a
    // single random linear constraint. No secret data is read here.
    pub fn adjoint(&self, w: &[F]) -> Vec<F> {
        let mut out = vec![ZERO; self.n];
        out.par_chunks_mut(D)
            .zip(self.a.par_chunks_exact(C))
            .for_each(|(dst, m)| {
                for j in 0..C {
                    dst[j % D] += w[j].scale(m[j]);
                }
                transpose(dst);
            });
        out
    }
}
// Signed weight-48 challenges act by negacyclic convolution in coefficient
// space and pointwise multiplication on commitments.
pub struct Challenge {
    pub terms: Vec<(usize, i64)>,
    pub freq: [u64; D],
}
impl Challenge {
    #[cfg(test)]
    pub fn draw(r: &mut Coins) -> Self {
        Self::batch(r, 1).pop().unwrap()
    }
    pub fn batch(r: &mut Coins, k: usize) -> Vec<Self> {
        // Preserve transcript consumption order, then transform independently.
        let draws: Vec<_> = (0..k).map(|_| Self::sparse(r)).collect();
        draws
            .into_par_iter()
            .map(|(terms, a)| Self {
                terms,
                freq: ntt(&a),
            })
            .collect()
    }
    fn sparse(r: &mut Coins) -> (Vec<(usize, i64)>, [i64; D]) {
        let mut a = [0; D];
        let mut terms = Vec::with_capacity(48);
        while terms.len() < 48 {
            let v = r.word();
            let j = v as usize % D;
            if a[j] != 0 {
                continue;
            }
            a[j] = 1 - 2 * ((v >> 8) & 1) as i64;
            terms.push((j, a[j]));
        }
        (terms, a)
    }
    #[cfg(test)]
    pub fn add(&self, x: &[i64], out: &mut [i64]) {
        self.add_digits(x, out, false)
    }
    fn add_digits(&self, x: &[i64], out: &mut [i64], sparse: bool) {
        assert_eq!(x.len(), out.len());
        for (a, b) in x.chunks_exact(D).zip(out.chunks_exact_mut(D)) {
            if sparse && a.iter().all(|&x| x == 0) {
                continue;
            }
            for &(j, s) in &self.terms {
                for k in j..D {
                    b[k] += s * a[k - j];
                }
                for k in 0..j {
                    b[k] -= s * a[D + k - j];
                }
            }
        }
    }
    pub fn apply_f(&self, x: &[F], adj: bool) -> Vec<F> {
        let mut out = vec![ZERO; D];
        for &(j, s) in &self.terms {
            for k in 0..D {
                let t = (k + j) % D;
                let sign = if k + j >= D { -s } else { s };
                if adj {
                    out[k] += x[t].times(sign)
                } else {
                    out[t] += x[k].times(sign)
                }
            }
        }
        out
    }
}
pub fn fold(cols: &[Vec<i64>], c: &[Challenge], sparse: bool) -> Vec<i64> {
    let n = cols[0].len();
    cols.par_iter()
        .zip(c)
        .fold(
            || vec![0; n],
            |mut acc, (w, q)| {
                q.add_digits(w, &mut acc, sparse);
                acc
            },
        )
        .reduce_with(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        })
        .unwrap()
}
#[test]
fn linear_maps() {
    let key = Key::new("test", D * 2);
    let mut rng = Coins::new(&[11; 32]);
    let c = Challenge::draw(&mut rng);
    let x: Vec<_> = (0..D * 2)
        .map(|_| (rng.word() % 501) as i64 - 250)
        .collect();
    let a = key.commit(&x);
    let mut y = vec![0; x.len()];
    c.add(&x, &mut y);
    for (j, b) in key.commit(&y).into_iter().enumerate() {
        assert_eq!(b, mul(a[j], c.freq[j % D]));
    }
    let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
    assert_eq!(
        w.iter().zip(a).fold(ZERO, |s, (f, v)| s + f.scale(v)),
        key.adjoint(&w)
            .iter()
            .zip(x)
            .fold(ZERO, |s, (f, v)| s + f.times(v))
    );
}

#[test]
fn projected_model_openings() {
    // Exercise all 18 rows on a whole bank of actual INT4 bit planes.
    // The blind is part of the preimage, including the negative coefficients.
    use crate::moe_transformer::{Model, Shape};
    let m = Model::new(Shape::SMALL, Some([6; 32]));
    let key = Key::new("bit columns", m.h + BLIND);
    let mut w = m.weights();
    for v in &mut w {
        hide(v);
    }
    let cm: Vec<_> = w.iter().map(|x| key.commit(x)).collect();
    let mut rng = Coins::new(&[15; 32]);
    for _ in 0..18 {
        let mut u = vec![0; key.n];
        let mut v = vec![0; C];
        for (col, c) in w.iter().zip(&cm) {
            let r = rng.word() as i8 as i64;
            for (x, &y) in u.iter_mut().zip(col) {
                *x += r * y;
            }
            for (x, &y) in v.iter_mut().zip(c) {
                *x = red(*x + mul(signed(r), y));
            }
        }
        assert_eq!(key.commit(&u), v);
    }
}

// Root preimages use one 256-ring block key. Bind the block index as
// well as its contents: independent random ring multipliers on each
// of the seven outputs combine the ordered blocks into one image.
pub const BLOCK: usize = 256 * D;
pub struct RootKey {
    base: Key,
    mix: Vec<u64>,
}
impl RootKey {
    pub fn new(label: &str, n: usize) -> Self {
        let base = Key::new(&format!("block/{label}"), n.min(BLOCK));
        let mut h = blake3::Hasher::new_derive_key("sparkprove/root-blocks/v3");
        h.update(label.as_bytes());
        h.update(&(n as u64).to_le_bytes());
        Self {
            base,
            mix: matrix(h.finalize().as_bytes(), C * n.div_ceil(BLOCK)),
        }
    }
    pub fn commit(&self, x: &[i64], sparse: bool) -> Image {
        x.par_chunks(BLOCK)
            .zip(self.mix.par_chunks(C))
            .map(|(block, mix)| {
                let mut v = vec![0; C];
                for (s, k) in block.chunks_exact(D).zip(self.base.a.chunks_exact(C)) {
                    if sparse && s.iter().all(|&x| x == 0) {
                        continue;
                    }
                    let u = ntt(s);
                    for j in 0..C {
                        v[j] = red(v[j] + mul(u[j % D], k[j]));
                    }
                }
                for (x, &m) in v.iter_mut().zip(mix) {
                    *x = mul(*x, m);
                }
                v
            })
            .reduce(
                || vec![0; C],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x = red(*x + y);
                    }
                    a
                },
            )
    }
    pub fn adjoint(&self, w: &[F], dest: &mut [F], parallel: bool) {
        let run = |(block, mix): (&mut [F], &[u64])| {
            let v: Vec<_> = w.iter().zip(mix).map(|(&x, &a)| x.scale(a)).collect();
            for (dst, m) in block.chunks_mut(D).zip(self.base.a.chunks_exact(C)) {
                for j in 0..C {
                    dst[j % D] += v[j].scale(m[j]);
                }
                transpose(dst);
            }
        };
        if parallel {
            dest.par_chunks_mut(BLOCK)
                .zip(self.mix.par_chunks(C))
                .for_each(run);
        } else {
            dest.chunks_mut(BLOCK).zip(self.mix.chunks(C)).for_each(run);
        }
    }
}

// Apply the forward butterfly to a cubic-extension row. The verifier
// evaluates <A^T w, eq> as <w, A eq> without constructing A^T w.
pub fn forward(a: &mut [F]) {
    assert_eq!(a.len(), D);
    let z = twiddles();
    for k in 0..8 {
        let d = 128 >> k;
        for (j, pair) in a.chunks_exact_mut(2 * d).enumerate() {
            let w = z[(1 << k) + j];
            for t in 0..d {
                let v = pair[t + d].scale(w);
                let u = pair[t];
                pair[t] = u + v;
                pair[t + d] = u - v;
            }
        }
    }
}
impl RootKey {
    pub fn at(&self, w: &[F], r: &[F], offset: usize, len: usize) -> F {
        const B: usize = BLOCK / D;
        let mut low = eq(&r[..8]);
        forward(&mut low);
        let middle = eq(&r[8..16]);
        let upper = eq(&r[16..]);
        // The start offset may split a logical block across two
        // consecutive equality weights. The final block can be short.
        let start = offset / D;
        (0..C / 64)
            .into_par_iter()
            .map(|chunk| {
                let pos = chunk * 64;
                let mut result = ZERO;
                for side in 0..2 {
                    let split = B - start % B;
                    let range = if side == 0 { 0..split } else { split..B };
                    if range.is_empty() {
                        continue;
                    }
                    let mut weights = [ZERO; 64];
                    let mut tail = [ZERO; 64];
                    for (b, mix) in self.mix.chunks_exact(C).enumerate() {
                        if b * B + range.start >= len / D {
                            break;
                        }
                        let scale = upper[start / B + b + side];
                        let dst = if b * B + range.end <= len / D {
                            &mut weights
                        } else {
                            &mut tail
                        };
                        for (x, &v) in dst.iter_mut().zip(&mix[pos..]) {
                            *x += scale.scale(v);
                        }
                    }
                    let short = len / D % B;
                    let mut u = [ZERO; 64];
                    let mut v = [ZERO; 64];
                    for i in range.take_while(|&i| i < len / D) {
                        let scale = middle[(start + i) % B];
                        let dst = if i < short { &mut u } else { &mut v };
                        for (x, &a) in dst.iter_mut().zip(&self.base.a[i * C + pos..]) {
                            *x += scale.scale(a);
                        }
                    }
                    for j in 0..64 {
                        result += w[pos + j]
                            * low[(pos + j) % D]
                            * (weights[j] * (u[j] + v[j]) + tail[j] * u[j]);
                    }
                }
                result
            })
            .reduce(|| ZERO, |a, b| a + b)
    }
}

#[test]
fn unaligned_block_adjoint() {
    let mut rng = Coins::new(&[9; 32]);
    let n = 2 * BLOCK + 7 * D;
    let key = RootKey::new("block test", n);
    let w: Vec<_> = (0..C).map(|_| rng.f()).collect();
    let r: Vec<_> = (0..18).map(|_| rng.f()).collect();
    let point = eq(&r);
    let mut t = vec![ZERO; n];
    key.adjoint(&w, &mut t, false);
    for offset in [0, 4 * D, BLOCK - 3 * D] {
        assert_eq!(
            key.at(&w, &r, offset, n),
            crate::sumcheck::dot(&t, &point[offset..offset + n])
        );
    }
}

// [X^k] a(X^-1) y(X) gives the scalar product of a with the kth
// signed rotation of y. All three evaluation planes share the same y.
pub fn correlations(a: &mut [[F; D]; 3], y: &[F]) {
    let mut fy = y.to_vec();
    forward(&mut fy);
    let inv = pow(D as u64, P - 2);
    let reverse = |v: &mut [F]| {
        v[1..].reverse();
        for x in &mut v[1..] {
            *x = -*x;
        }
    };
    for v in a {
        reverse(v);
        forward(v);
        for (z, &u) in v.iter_mut().zip(&fy) {
            *z = (*z * u).scale(inv);
        }
        transpose(v);
        reverse(v);
    }
}

#[test]
fn rotation_products() {
    let mut rng = Coins::new(&[92; 32]);
    let a = std::array::from_fn(|_| std::array::from_fn(|_| rng.f()));
    let y: [F; D] = std::array::from_fn(|_| rng.f());
    let mut v = a;
    correlations(&mut v, &y);
    for p in 0..3 {
        for k in 0..D {
            let expected = (0..D).fold(ZERO, |s, j| {
                let x = a[p][j] * y[(j + k) % D];
                if j + k < D {
                    s + x
                } else {
                    s - x
                }
            });
            assert_eq!(expected, v[p][k]);
        }
    }
}
