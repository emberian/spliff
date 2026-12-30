#[cfg(test)]
use crate::transcript::Coins;
use crate::{field::*, ntt::*};
use rayon::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use std::ffi::c_char;
use std::ffi::c_void;
#[cfg(not(target_arch = "wasm32"))]
extern "C" {
    fn gpu_init(source: *const c_char) -> i32;
    fn gpu_run(
        op: i32,
        x: u32,
        y: u32,
        data: *const *const c_void,
        sizes: *const usize,
        count: i32,
        output: i32,
    ) -> i32;
}
// Only native provers can dispatch Metal kernels. Keep the verifier
// free of GPU imports even when a caller retains a proving branch.
#[cfg(target_arch = "wasm32")]
pub fn init() {
    unreachable!("prover only")
}
#[cfg(not(target_arch = "wasm32"))]
pub fn init() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        let s = concat!(include_str!("../csrc/cone.metal"), "\0");
        assert_eq!(
            unsafe { gpu_init(s.as_ptr().cast()) },
            1,
            "Metal 4 unavailable"
        );
    });
}
type Buf = (*const c_void, usize);
fn buf<T>(x: &[T]) -> Buf {
    (x.as_ptr().cast(), std::mem::size_of_val(x))
}
#[cfg(target_arch = "wasm32")]
fn launch<T>(_: i32, _: usize, _: usize, _: &[Buf], _: usize, _: &mut [T]) {
    unreachable!("prover only")
}
#[cfg(not(target_arch = "wasm32"))]
fn launch<T>(op: i32, x: usize, y: usize, inputs: &[Buf], j: usize, out: &mut [T]) {
    let mut a = inputs.to_vec();
    a.insert(j, (out.as_mut_ptr().cast(), std::mem::size_of_val(out)));
    let (p, n): (Vec<_>, Vec<_>) = a.into_iter().unzip();
    assert_eq!(
        unsafe {
            gpu_run(
                op,
                x as u32,
                y as u32,
                p.as_ptr(),
                n.as_ptr(),
                p.len() as i32,
                j as i32,
            )
        },
        1
    );
}
pub fn pack(w: &[Vec<i64>], h: usize) -> Vec<u32> {
    let mut out = vec![0; w.len() * h / 32];
    out.par_chunks_mut(h / 32).zip(w).for_each(|(dst, x)| {
        for (a, r) in dst.iter_mut().zip(x[..h].chunks_exact(32)) {
            *a = r
                .iter()
                .enumerate()
                .fold(0, |s, (j, &bit)| s | ((bit as u32) << j));
        }
    });
    out
}
// None selects auditing mode. With a public schedule, one byte describes
// the eight potentially live words of a ring, regardless of their values.
pub fn public_mask(m: &Model, cone: Option<&Cone>, n: usize) -> Vec<u8> {
    let mut mask = vec![0; n / D];
    let mut set = |i: usize| mask[i / 8] |= 1 << (i % 8);
    for mat in &m.mats {
        for row in 0..mat.rows {
            let start = m.row(mat, row) / 32;
            for i in start..start + mat.width / 8 {
                set(i);
            }
        }
    }
    if let Some(c) = cone {
        let start = m.k * m.h / 32;
        let stride = c.lanes() / 32;
        let end = start + c.bits * stride;
        mask[start / 8..end / 8].fill(255);
        if !end.is_multiple_of(8) {
            mask[end / 8] = (1 << (end % 8)) - 1;
        }
        for &(plane, len, prefix) in &c.zero_prefixes {
            let zero = if prefix == c.tokens.len() {
                stride
            } else {
                prefix / 32
            };
            for j in plane..plane + len {
                let i = start + j * stride;
                mask[i / 8] &= !(((1 << zero) - 1) << (i % 8));
            }
        }
        c.mask_routed(start, &mut mask);
    }
    mask
}
fn schedule(mask: Option<&[u8]>, words: usize) -> [Buf; 2] {
    // Both flag values and the unused placeholder have static lifetimes.
    let (flag, live): (&'static [u8], &[u8]) = match mask {
        None => (&[0], &[0]),
        Some(m) => {
            assert_eq!(m.len() * 8, words);
            (&[1], m)
        }
    };
    [buf(flag), buf(live)]
}

pub fn commit(key: &Key, packed: &[u32], cols: &[Vec<i64>], mask: Option<&[u8]>) -> Vec<Image> {
    init();
    let h = key.n - BLIND;
    let tile = 8;
    assert!(h.is_multiple_of(D));
    assert_eq!(packed.len(), cols.len() * h / 32);
    let bkey = Key::from_slice(BLIND, key.a[h * RANK..].to_vec());
    let mut out = Vec::with_capacity(cols.len());
    let mut v = vec![0u64; cols.len().min(128) * tile * C];
    for (w, part) in cols.chunks(128).zip(packed.chunks(128 * h / 32)) {
        let start = out.len() * h / D;
        let [flag, live] = schedule(mask.map(|s| &s[start..start + part.len() / 8]), part.len());
        v.truncate(w.len() * tile * C);
        launch(
            0,
            tile,
            w.len(),
            &[
                buf(part),
                buf(&key.a[..h * RANK]),
                buf(twiddles()),
                buf(&[(h / D) as u32, tile as u32]),
                flag,
                live,
            ],
            3,
            &mut v,
        );
        let images: Vec<_> = v
            .par_chunks(tile * C)
            .zip(w)
            .map(|(y, x)| {
                let mut s = bkey.commit(x);
                for a in y.chunks(C) {
                    for (u, &v) in s.iter_mut().zip(a) {
                        *u = red(*u + v);
                    }
                }
                s
            })
            .collect();
        out.extend(images);
    }
    out
}
pub fn projection(seed: &[u8; 32], h: usize) -> Vec<u32> {
    let mut v = vec![0; 256 * h / 16];
    v.par_chunks_mut(4096).enumerate().for_each(|(i, chunk)| {
        let mut r = blake3::Hasher::new_keyed(seed).finalize_xof();
        r.set_position((i * 4096 * 4) as u64);
        let mut words = [0u8; 16384];
        r.fill(&mut words);
        for (dst, w) in chunk.chunks_exact_mut(4).zip(words.chunks_exact(16)) {
            let a = u64::from_le_bytes(w[..8].try_into().unwrap());
            let b = u64::from_le_bytes(w[8..].try_into().unwrap());
            dst.copy_from_slice(&[a as u32, b as u32, (a >> 32) as u32, (b >> 32) as u32]);
        }
    });
    v
}
pub fn stats(bits: &[u32], h: usize, j: &[u32], mask: Option<&[u8]>) -> (Vec<u32>, Vec<i32>) {
    init();
    let k = bits.len() * 32 / h;
    assert!(k > 0 && k.is_multiple_of(64) && h.is_multiple_of(D));
    assert_eq!(bits.len() * 32, k * h);
    assert_eq!(j.len(), 256 * h / 16);
    let [flag, live] = schedule(mask, bits.len());
    let rings = bits.len() / (64 * 8);
    let stripes = rings.div_ceil(512).min(16);
    let mut g = vec![0u32; 4096 * stripes];
    let mut y = vec![0i32; 256 * k];
    launch(
        1,
        16 * stripes,
        16,
        &[buf(bits), buf(&[rings as u32, stripes as u32]), flag, live],
        1,
        &mut g,
    );
    launch(
        2,
        32,
        k,
        &[buf(bits), buf(j), buf(&[(h / 32) as u32]), flag, live],
        2,
        &mut y,
    );
    let (first, rest) = g.split_at_mut(4096);
    for row in rest.chunks_exact(4096) {
        for (x, &v) in first.iter_mut().zip(row) {
            *x += v;
        }
    }
    g.truncate(4096);
    (g, y)
}
#[test]
fn cpu_matches_metal() {
    let h = 4096;
    let key = Key::new("test gpu", h + BLIND);
    let mut rng = Coins::new(&[4; 32]);
    let w: Vec<_> = (0..64)
        .map(|_| {
            let mut v: Vec<_> = (0..h).map(|_| (rng.word() & 1) as i64).collect();
            hide(&mut v);
            v
        })
        .collect();
    assert_eq!(
        commit(
            &key,
            &pack(&w, h),
            &w.iter().map(|v| v[h..].to_vec()).collect::<Vec<_>>(),
            None
        ),
        w.iter().map(|v| key.commit(v)).collect::<Vec<_>>()
    );
    let j = projection(&[17; 32], h);
    let (g, y) = stats(&pack(&w, h), h, &j, None);
    for a in 0..64 {
        for b in 0..64 {
            assert_eq!(
                g[a * 64 + b] as i64,
                (0..h).map(|i| w[a][i] * w[b][i]).sum::<i64>()
            );
        }
        for b in 0..256 {
            let mut s = 0;
            for (i, &bit) in w[a][..h].iter().enumerate() {
                let p = 2 * ((b * h + i) / 32);
                s += bit * (((j[p] >> (i % 32)) & 1) as i64 - ((j[p + 1] >> (i % 32)) & 1) as i64);
            }
            assert_eq!(y[a * 256 + b] as i64, s);
        }
    }
}

use crate::{moe_transformer::Model, positive_cone::Cone, sumcheck::Pair};
extern "C" {
    fn gpu_alloc(n: usize, ptr: *mut *mut Pair) -> *mut c_void;
    fn gpu_drop(b: *mut c_void);
    fn gpu_round(
        src: *mut c_void,
        dst: *mut c_void,
        scratch: *mut c_void,
        r: *const F,
        n: u32,
        fold: u32,
        groups: u32,
    ) -> i32;
}
pub struct Table {
    buf: *mut c_void,
    ptr: *mut Pair,
    n: usize,
}
impl Table {
    pub fn new(n: usize) -> Self {
        init();
        let mut ptr = std::ptr::null_mut();
        let buf = unsafe { gpu_alloc(n.checked_mul(size_of::<Pair>()).unwrap(), &mut ptr) };
        assert!(!ptr.is_null() && !buf.is_null(), "Metal table ({n} pairs)");
        Self { buf, ptr, n }
    }
    pub fn data(&mut self) -> &mut [Pair] {
        // MTLBuffer owns zero-initialised shared storage until drop. Dispatch
        // waits for completion and borrows the tables exclusively.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.n) }
    }
    pub fn dispatch(
        &mut self,
        tmp: &mut Self,
        sums: &mut Self,
        n: usize,
        x: Option<F>,
        stride: usize,
        in_place: bool,
    ) -> Pair {
        let groups = n.div_ceil(if x.is_some() { 1024 } else { 512 }).min(sums.n);
        assert!((n - 1) * stride < self.n && (in_place || tmp.n >= n.div_ceil(2)));
        let action = if x.is_none() {
            0
        } else if in_place {
            2
        } else {
            1
        };
        let mode = action + 4 * (stride - 1);
        unsafe {
            assert_eq!(
                gpu_round(
                    self.buf,
                    tmp.buf,
                    sums.buf,
                    &x.unwrap_or(ZERO),
                    n.try_into().unwrap(),
                    mode as u32,
                    groups as u32
                ),
                1
            );
        }
        sums.data()[..groups]
            .iter()
            .fold([ZERO; 2], |[a, b], &[u, v]| [a + u, b + v])
    }
}
impl Drop for Table {
    fn drop(&mut self) {
        unsafe { gpu_drop(self.buf) }
    }
}

pub fn activations_into(c: &Cone, out: &mut [u32]) {
    init();
    let words = c.lanes() / 32;
    assert_eq!(out.len(), c.bits * words);
    launch(
        3,
        c.cells.len().div_ceil(8),
        words,
        &[
            buf(&c.cells),
            buf(&c.values),
            buf(&[c.cells.len() as u32, c.tokens.len() as u32, words as u32, 0]),
        ],
        2,
        out,
    );
}
pub fn weights(m: &Model) -> Vec<u32> {
    init();
    if m.mats.iter().any(|mat| mat.width % 32 != 0) {
        return pack(&m.weights(), m.h);
    }
    let mut result = vec![0; m.h * m.k / 32];
    for mat in &m.mats {
        let mut words = vec![0; mat.w.len() / 8];
        launch(
            4,
            mat.w.len().div_ceil(256),
            1,
            &[buf(&mat.w), buf(&[mat.rows as u32, mat.width as u32])],
            1,
            &mut words,
        );
        for (o, v) in words.chunks_exact(mat.width / 8).enumerate() {
            let j = m.row(mat, o) / 32;
            result[j..j + v.len()].copy_from_slice(v);
        }
    }
    result
}

#[test]
fn metal_products_and_planes() {
    use crate::{moe_transformer::*, positive_cone::Mode};
    let m = Model::new(Shape::SMALL, Some([7; 32]));
    let (_, c) = run(&m, &[0, 1, 2, 4], 2, Mode::Prove, None);
    let mut bits = vec![0; c.bits * c.lanes() / 32];
    activations_into(&c, &mut bits);
    for (i, cell) in c.cells.iter().enumerate() {
        for t in 0..c.tokens.len() {
            let z = c.values[t * c.cells.len() + i] + cell.bias;
            for j in 0..cell.bits {
                assert_eq!(
                    bits[(cell.start + j) as usize] >> t & 1,
                    (z >> j) as u32 & 1
                );
            }
        }
    }
    c.pack_routed(&mut bits);
    let mut rng = Coins::new(&[3; 32]);
    let n = 130003;
    let mut src = Table::new(n);
    let mut dst = Table::new(n.div_ceil(2));
    let mut sums = Table::new(43);
    for a in src.data() {
        *a = [rng.f(), rng.f()];
    }
    let x = rng.f();
    let [a, b] = src.dispatch(&mut dst, &mut sums, n, None, 1, false);
    src.dispatch(&mut dst, &mut sums, n, Some(x), 1, false);
    let mut ans = [ZERO; 2];
    for (v, z) in src.data().chunks(2).zip(dst.data()) {
        let [u, w] = v[0];
        let [y, t] = v.get(1).copied().unwrap_or([ZERO; 2]);
        ans[0] += u * w;
        ans[1] += (y - u) * (t - w);
        assert_eq!(*z, [u.lerp(y, x), w.lerp(t, x)]);
    }
    assert_eq!([a, b], ans);
}
pub fn fold_bits(bits: &[u32], h: usize, q: &[Challenge], mask: Option<&[u8]>) -> Vec<i64> {
    init();
    let [flag, live] = schedule(mask, bits.len());
    assert!(h.is_multiple_of(D));
    assert_eq!(bits.len() * 32, q.len() * h);
    let terms: Vec<_> = q
        .iter()
        .flat_map(|a| a.terms.iter().map(|&(i, s)| i as i32 + 256 * s as i32))
        .collect();
    let mut partial = vec![0i32; h * q.len().div_ceil(32)];
    launch(
        6,
        h / D,
        q.len().div_ceil(32),
        &[
            buf(bits),
            buf(&terms),
            buf(&[(h / D) as u32, q.len() as u32]),
            flag,
            live,
        ],
        2,
        &mut partial,
    );
    let mut z = vec![0; h];
    for v in partial.chunks(h) {
        for (x, &y) in z.iter_mut().zip(v) {
            *x += i64::from(y);
        }
    }
    z
}

#[test]
fn signed_planes_and_sparse_fold() {
    let m = Model::new(crate::moe_transformer::Shape::MATCH, Some([57; 32]));
    let packed = weights(&m);
    for mat in &m.mats {
        for (o, row) in mat.w.chunks_exact(mat.width).enumerate() {
            let at = m.row(mat, o);
            for (i, &v) in row.iter().enumerate() {
                for b in 0..4 {
                    let j = at + b * mat.width + i;
                    assert_eq!(packed[j / 32] >> (j % 32) & 1, (v as u32 >> b) & 1);
                }
            }
        }
    }
    let mut rng = Coins::new(&[7; 32]);
    let q: Vec<_> = (0..35).map(|_| Challenge::draw(&mut rng)).collect();
    let h = 8 * D;
    let cols: Vec<_> = (0..q.len())
        .map(|k| {
            (0..h)
                .map(|i| ((packed[(k * h + i) / 32] >> (i % 32)) & 1) as i64)
                .collect()
        })
        .collect();
    assert_eq!(
        fold_bits(&packed[..h * q.len() / 32], h, &q, None),
        fold(&cols, &q, false)
    );
}

#[test]
fn sparse_tiles_match_dense_and_cpu() {
    // Exercise a partial final stripe, diagonal tiles and the second
    // commitment dispatch. Exactly one live bit in each possible word.
    let h = 33 * D;
    let key = Key::new("sparse gpu", h + BLIND);
    let cols = vec![vec![0; BLIND]; 192];
    let mut bits = vec![0u32; cols.len() * h / 32];
    let mut live = vec![255u8; bits.len() / 8];
    for (j, ring) in bits.chunks_exact_mut(8).enumerate() {
        if j % 5 == 0 {
            live[j] = 0;
        } else if j % 3 == 0 {
            ring[j % 8] = 1 << (j % 32);
        } else if j % 7 == 0 {
            ring.fill(u32::MAX);
        }
    }
    let cm = commit(&key, &bits, &cols, None);
    assert_eq!(cm, commit(&key, &bits, &cols, Some(&live)));
    for col in [0, 1, 127, 128, 191] {
        let mut input = vec![0; h + BLIND];
        for (i, dst) in input[..h].iter_mut().enumerate() {
            *dst = i64::from(bits[(col * h + i) / 32] >> (i % 32) & 1);
        }
        assert_eq!(cm[col], key.commit(&input));
    }
    let j = projection(&[83; 32], h);
    let (g, y) = stats(&bits, h, &j, None);
    assert_eq!((g.clone(), y), stats(&bits, h, &j, Some(&live)));
    let mut rng = Coins::new(&[14; 32]);
    let q = Challenge::batch(&mut rng, cols.len());
    assert_eq!(
        fold_bits(&bits, h, &q, None),
        fold_bits(&bits, h, &q, Some(&live))
    );
    for bits in [&bits[..], &bits.repeat(6)[..]] {
        let gram = if bits.len() == live.len() * 8 {
            g.clone()
        } else {
            stats(bits, h, &j, None).0
        };
        let n = bits.len() / 64;
        for (a, lhs) in bits.chunks_exact(n).enumerate() {
            for (b, rhs) in bits.chunks_exact(n).enumerate() {
                let dot: u32 = lhs
                    .iter()
                    .zip(rhs)
                    .map(|(&x, &y)| (x & y).count_ones())
                    .sum();
                assert_eq!(gram[64 * a + b], dot);
            }
        }
    }
}

#[test]
fn public_schedule_only_marks_structural_zeros() {
    use crate::{moe_transformer::*, positive_cone::Mode};
    for len in [1, 33, 65, 128] {
        let m = Model::new(Shape::SMALL, Some([61; 32]));
        let prompt: Vec<_> = (0..len).map(|i| i % m.sh.vocab).collect();
        let (_, c) = run(&m, &prompt, 1, Mode::Prove, None);
        let mut bits = weights(&m);
        let start = bits.len();
        let end = start + c.bits * c.lanes() / 32;
        bits.resize(end.next_multiple_of(m.h / 32), 0);
        activations_into(&c, &mut bits[start..end]);
        c.pack_routed(&mut bits[start..]);
        let mask = public_mask(&m, Some(&c), bits.len() * 32);
        assert!(mask.contains(&0));
        for (j, word) in bits.iter().enumerate() {
            if mask[j / 8] & (1 << (j % 8)) == 0 {
                assert_eq!(*word, 0, "len {len} word {j}");
            }
        }
    }
}
