//! Verifier side of csrc/cap.cpp. The wire hashes decoded u64 coefficients,
//! including the seven nonconstant coordinates of each masked lift.
use crate::{
    field::{log, F, P},
    ntt::C,
    profile, stream,
    transcript::Check,
};
use std::{
    array::from_fn,
    cell::RefCell,
    collections::BTreeMap,
    ops::{Add, Mul, Sub},
};

use crate::q36::{mul, red, reduce, MASK, OMEGA, Q};
const BLIND: usize = 23;
const STRIDE: usize = 10 * C / 64 + BLIND;
const BASE: u64 = 149;
const PLANES: usize = 5;
const AUX: usize = 3;
const REPS: usize = 5;
const CHECKS: usize = 33;
const EXP: [usize; 8] = [1, 9, 5, 13, 3, 11, 7, 15];
fn signed(v: i64) -> u64 {
    if v < 0 {
        (v + Q as i64) as u64
    } else {
        v as u64
    }
}
#[derive(Copy, Clone, Default, PartialEq)]
#[repr(transparent)]
struct K([u64; 8]);
const ZERO: K = K([0; 8]);
const ONE: K = K([1, 0, 0, 0, 0, 0, 0, 0]);
type Slots = [K; 8];
impl K {
    fn scale(self, x: u64) -> Self {
        K(self.0.map(|v| mul(v, x)))
    }
}
impl Add for K {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        K(from_fn(|j| red(self.0[j] + r.0[j])))
    }
}
impl Sub for K {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        K(from_fn(|j| red(self.0[j] + Q - r.0[j])))
    }
}
impl Mul for K {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        let mut d = Dot::default();
        d.add(&self, &r);
        d.value()
    }
}

// Accumulate the low and mixed products in separate lanes. 2^36 = 303
// in Q. Even the longest inner product (<1024 rings x 8 coefficients)
// fits without carrying or reducing inside the convolution.
#[derive(Default)]
struct Dot {
    lo: [u64; 16],
    cross: [u64; 16],
}
impl Dot {
    #[inline]
    fn add(&mut self, a: &K, b: &K) {
        use core::arch::wasm32::*;
        // Each vector holds two consecutive coefficients. Products of
        // 18-bit halves need only widening 32-bit multiplication.
        unsafe {
            let p = b.0.as_ptr();
            for j in (0..8).step_by(4) {
                let x = v128_load(p.add(j).cast());
                let y = v128_load(p.add(j + 2).cast());
                let low = v128_and(i32x4_shuffle::<0, 2, 4, 6>(x, y), u32x4_splat(0x3ffff));
                let high = i32x4_shuffle::<0, 2, 4, 6>(u64x2_shr(x, 18), u64x2_shr(y, 18));
                for (i, &v) in a.0.iter().enumerate() {
                    let l = u32x4_splat(v as u32 & 0x3ffff);
                    let h = u32x4_splat((v >> 18) as u32);
                    let t = u32x4_splat((v >> 18) as u32 * 303);
                    // i+j+3 <= 14, including unaligned stores.
                    macro_rules! pair {
                        ($op:ident,$off:expr) => {
                            let p = self.lo.as_mut_ptr().add(i + j + $off).cast();
                            let q = self.cross.as_mut_ptr().add(i + j + $off).cast();
                            let u = u64x2_add($op(l, low), $op(t, high));
                            let v = u64x2_add($op(h, low), $op(l, high));
                            v128_store(p, u64x2_add(v128_load(p), u));
                            v128_store(q, u64x2_add(v128_load(q), v));
                        };
                    }
                    pair!(u64x2_extmul_low_u32x4, 0);
                    pair!(u64x2_extmul_high_u32x4, 2);
                }
            }
        }
    }
    fn value(self) -> K {
        let coeff = |i: usize| {
            reduce(self.lo[i] + ((self.cross[i] & 0x3ffff) << 18) + 303 * (self.cross[i] >> 18))
        };
        K(from_fn(|j| red(coeff(j) + mul(OMEGA, coeff(j + 8)))))
    }
}
// For a matrix projection one operand is constant over all rows.
// Pre-rotate it in K (X^8 = OMEGA). Splitting just that operand
// gives two ordinary i64 sums, each below 7 * 8 * 2^54.
struct Rotations {
    lo: [u64; 16],
    hi: [u64; 16],
}
impl Rotations {
    fn new(k: K) -> Self {
        let a: [u64; 16] = from_fn(|i| {
            if i < 8 {
                mul(k.0[i], OMEGA)
            } else {
                k.0[i - 8]
            }
        });
        Self {
            lo: a.map(|x| x & 0x3ffff),
            hi: a.map(|x| x >> 18),
        }
    }
    #[inline(always)]
    fn dot(row: &[Slots], coeff: &[[Rotations; 8]], s: usize) -> K {
        debug_assert!(row.len() <= 7);
        let mut lo = [0; 8];
        let mut hi = [0; 8];
        for (slots, a) in row.iter().zip(coeff) {
            let r = &a[s];
            for (i, &x) in slots[s].0.iter().enumerate() {
                for j in 0..8 {
                    lo[j] += x * r.lo[8 + j - i];
                    hi[j] += x * r.hi[8 + j - i];
                }
            }
        }
        K(from_fn(|j| {
            reduce(lo[j] + ((hi[j] & 0x3ffff) << 18) + 303 * (hi[j] >> 18))
        }))
    }
}
const POW: [u64; 16] = {
    let mut t = [1; 16];
    let mut i = 1;
    while i < 16 {
        t[i] = ((t[i - 1] as u128 * OMEGA as u128) % Q as u128) as u64;
        i += 1;
    }
    t
};
const DUAL_SCALES: [[u64; 8]; 8] = {
    let mut a = [[0; 8]; 8];
    let mut s = 0;
    while s < 8 {
        let mut j = 0;
        while j < 8 {
            let inv8 = Q - (Q - 1) / 8;
            let z = POW[(16 - (j * EXP[s]).div_ceil(8)) & 15];
            a[s][j] = (inv8 as u128 * z as u128 % Q as u128) as u64;
            j += 1;
        }
        s += 1;
    }
    a
};
fn slots<const DUAL: bool>(mut v: [u64; 64]) -> Slots {
    for (d, roots) in [(32, &[4][..]), (16, &[2, 6][..]), (8, &[1, 5, 3, 7][..])] {
        for (pair, &e) in v.chunks_exact_mut(2 * d).zip(roots) {
            let z = POW[if DUAL { 16 - e } else { e }];
            for i in 0..d {
                let x = pair[i];
                let y = mul(pair[i + d], z);
                pair[i] = red(x + y);
                pair[i + d] = red(x + Q - y);
            }
        }
    }
    from_fn(|s| {
        let mut k = ZERO;
        for j in 0..8 {
            let e = j * EXP[s];
            let x = v[8 * s + j];
            if DUAL {
                k.0[(8 - (e & 7)) & 7] = mul(x, DUAL_SCALES[s][j]);
            } else {
                k.0[e & 7] = mul(x, POW[e >> 3]);
            }
        }
        k
    })
}
fn eq(r: &[K]) -> Vec<K> {
    let mut v = vec![ZERO; 1 << r.len()];
    v[0] = ONE;
    for (i, &x) in r.iter().enumerate() {
        for j in 0..1 << i {
            let t = v[j] * x;
            v[j + (1 << i)] = t;
            v[j] = v[j] - t;
        }
    }
    v
}
struct Wire<'a> {
    buf: &'a [u8],
    tr: blake3::Hasher,
}
impl Wire<'_> {
    fn take(&mut self, n: usize) -> Check<&[u8]> {
        let (a, b) = self.buf.split_at_checked(n).ok_or("short cap")?;
        self.buf = b;
        Ok(a)
    }
    fn field(&mut self, v: &mut [u64]) -> Check<()> {
        let mut x = 0u64;
        let mut bits = 0;
        let mut b = self.take((v.len() * 36).div_ceil(8))?.iter();
        for dst in v.iter_mut() {
            while bits < 36 {
                x |= (*b.next().unwrap() as u64) << bits;
                bits += 8;
            }
            *dst = x & MASK;
            if *dst >= Q {
                return Err("noncanonical cap");
            }
            x >>= 36;
            bits -= 36;
        }
        if x != 0 {
            return Err("cap padding");
        }
        for &x in v.iter() {
            self.tr.update(&x.to_le_bytes());
        }
        Ok(())
    }
    fn read(&mut self) -> Check<K> {
        let mut x = ZERO;
        self.field(&mut x.0)?;
        Ok(x)
    }
    fn image(&mut self, n: usize) -> Check<Vec<K>> {
        (0..8 * n).map(|_| self.read()).collect()
    }
    fn coin(&self, tag: &str, i: usize) -> K {
        let mut reader = blake3::Hasher::new()
            .update(b"spliff/k0_36/v2\0")
            .update(tag.as_bytes())
            .update(&[0])
            .update(self.tr.finalize().as_bytes())
            .update(&(i as u64).to_le_bytes())
            .finalize_xof();
        let mut buf = [0; 64];
        let mut pos = 64;
        K(from_fn(|_| loop {
            if pos == 64 {
                reader.fill(&mut buf);
                pos = 0
            }
            pos += 8;
            let x = u64::from_le_bytes(buf[pos - 8..pos].try_into().unwrap()) & MASK;
            if x < Q {
                break x;
            }
        }))
    }
    fn alpha(&self, id: usize, rank: usize) -> Vec<K> {
        (0..8 * rank)
            .map(|j| self.coin("matrix", id * 4096 + j))
            .collect()
    }
}

#[derive(Default)]
struct Keys {
    slots: BTreeMap<(usize, usize), Vec<Slots>>,
    matrices: BTreeMap<(usize, usize), crate::poly::Matrix>,
}
thread_local! {
    static KEYS: RefCell<Keys> = RefCell::default();
}
pub fn clear() {
    KEYS.with_borrow_mut(|k| *k = Keys::default())
}
impl Keys {
    fn ensure_evaluated(&mut self, id: usize, n: usize, rank: usize) {
        self.matrices
            .entry((id, rank))
            .or_default()
            .ensure(id, n, rank);
    }
    fn ensure(&mut self, id: usize, n: usize, rank: usize) {
        let v = self.slots.entry((id, rank)).or_default();
        if v.len() >= n * rank {
            return;
        }
        v.reserve_exact(n * rank - v.len());
        let mut slots = [ZERO; 8];
        let mut i = 0;
        stream::expand(id, rank, v.len() / rank, n, |x| {
            slots[i] = K(x);
            i += 1;
            if i == 8 {
                v.push(slots);
                i = 0
            }
        });
    }
    fn matrix(&self, id: usize, n: usize, rank: usize) -> &[Slots] {
        &self.slots[&(id, rank)][..n * rank]
    }
    fn project(&self, id: usize, alpha: &[K], dst: &mut [Slots]) {
        let rank = alpha.len() / 8;
        let coeff: Vec<_> = alpha
            .chunks_exact(8)
            .map(|v| from_fn(|i| Rotations::new(v[i])))
            .collect();
        for (row, out) in self.matrix(id, dst.len(), rank).chunks_exact(rank).zip(dst) {
            for s in 0..8 {
                out[s] = Rotations::dot(row, &coeff, s)
            }
        }
    }
}
struct Form {
    q: Vec<Slots>,
    target: K,
}
impl Form {
    fn new(n: usize) -> Self {
        Self {
            q: vec![[ZERO; 8]; n],
            target: ZERO,
        }
    }
    fn bind(&mut self, keys: &Keys, t: &Wire, id: usize, at: usize, n: usize, img: &[K]) {
        let a = t.alpha(id, img.len() / 8);
        keys.project(id, &a, &mut self.q[at..at + n]);
        for (&x, &y) in a.iter().zip(img) {
            self.target = self.target + x * y;
        }
    }
    fn plane(&mut self, at: usize, s: usize, mut x: K, n: usize) {
        for r in &mut self.q[at..at + n] {
            r[s] = r[s] + x;
            x = x.scale(BASE);
        }
    }
}

#[derive(Clone, Copy)]
struct Hop {
    id: usize,
    m: usize,
    h: usize,
    n: usize,
    rank: usize,
    dz: usize,
    rows: usize,
    vars: usize,
    maskrings: usize,
    off: usize,
    cm: usize,
    ev: usize,
    next: usize,
    row_op: u64,
}
impl Hop {
    fn new(step: usize, rings: usize) -> Self {
        let (m, rank, dz, row_op) = [
            (32, 5, 3, 3210),
            (12, 5, 2, 1378),
            (8, 5, 2, 992),
            (6, 5, 2, 790),
            (3, 27, 0, 472),
        ][step];
        let h = rings.div_ceil(m);
        let rows = log(h);
        let slots = rows + 3;
        let vars = slots + log(m);
        let maskrings = PLANES * (if dz == 0 { slots + vars } else { 2 * vars }).div_ceil(8);
        let n = h + if dz == 0 { maskrings + 51 } else { 1 };
        let off = n * dz;
        let cm = m * rank * PLANES + maskrings + BLIND;
        let ev = m * PLANES + BLIND;
        Self {
            id: 100 + 4 * step,
            m,
            h,
            n,
            rank,
            dz,
            rows,
            vars,
            maskrings,
            off,
            cm,
            ev,
            next: off + cm + ev,
            row_op,
        }
    }
}
fn layout(count: usize, len: usize, folded: usize) -> Check<(usize, [Hop; 5])> {
    let digits = count * STRIDE * 64 + 3 * len - folded + 64 * BLIND;
    if digits % 64 != 0 || digits > 2_000_000 {
        return Err("bridge size");
    }
    let rings = digits / 64 + AUX + PLANES;
    let mut n = rings;
    Ok((
        rings,
        from_fn(|i| {
            let h = Hop::new(i, n);
            n = h.next;
            h
        }),
    ))
}
pub fn prepare(count: usize, len: usize, folded: usize) -> Check<()> {
    let (rings, hops) = layout(count, len, folded)?;
    KEYS.with_borrow_mut(|k| {
        for i in 0..count {
            k.ensure_evaluated(i, STRIDE, 6)
        }
        k.ensure_evaluated(count, rings - AUX - PLANES - count * STRIDE, 7);
        for h in hops {
            if h.dz == 0 {
                k.ensure_evaluated(h.id, h.n, h.rank);
            } else {
                k.ensure(h.id, h.n, h.rank);
                k.ensure(h.id + 1, h.cm, 6);
                k.ensure(h.id + 2, h.ev, 6)
            }
        }
    });
    Ok(())
}
// Inverse lift of the 61-bit equation. Each digit of a radix-85
// preimage is checked in all five independent limb combinations.
fn bridge(t: &mut Wire, rings: usize, count: usize, img: &[u64], target: F) -> Check<(Form, Lift)> {
    let data = rings - AUX - PLANES;
    // The first sumcheck point is known before the verifier needs the
    // coefficient. Keep the matrix projections factored until then.
    let mut f = Form::new(PLANES);
    let mut alphas = Vec::with_capacity(count + 1);
    for i in 0..=count {
        let rank = if i < count { 6 } else { 7 };
        let image: Vec<_> = img[i * 6 * 64..][..rank * 64]
            .chunks_exact(8)
            .map(|v| K(v.try_into().unwrap()))
            .collect();
        let a = t.alpha(i, rank);
        for (&x, &y) in a.iter().zip(&image) {
            f.target = f.target + x * y;
        }
        alphas.push(a);
    }

    let mut beta = [[0; REPS]; CHECKS];
    let mut extras = [[0; AUX * 64]; REPS];
    let mut lift = [ZERO; REPS];
    let mut pad = [0; REPS];
    for rep in 0..REPS {
        for j in 0..CHECKS {
            let c = j / 11;
            let i = j % 11;
            let b = t.coin("limb equation", rep * CHECKS + j).0[0];
            beta[j][rep] = b;
            lift[rep].0[0] = red(lift[rep].0[0] + mul(b, (target.0[c] >> (6 * i)) & 63));
            let mut add = |index: usize, scale: u64| {
                let a = mul(b, scale);
                for (k, p) in [1, 85, 7225, 614125, 4000000].into_iter().enumerate() {
                    let x = &mut extras[rep][5 * index + k];
                    *x = red(*x + mul(a, p));
                }
            };
            add(11 * c, Q - ((P >> (6 * i)) & 63));
            if i > 0 {
                add(j, 1)
            }
            if i < 10 {
                add(j + 1, Q - 64)
            }
        }
        pad[rep] = t.coin("zero trace", rep).0[0];
    }
    for x in &mut lift {
        t.field(&mut x.0[1..])?;
    }
    let mu: [K; REPS] = from_fn(|i| t.coin("combine lifts", i));
    for i in 0..REPS {
        f.plane(0, i, mu[i].scale(pad[i]), PLANES);
        f.target = f.target + mu[i] * lift[i];
    }
    Ok((
        f,
        Lift {
            alphas,
            beta,
            mu,
            extras,
            data,
        },
    ))
}
struct Lift {
    alphas: Vec<Vec<K>>,
    beta: [[u64; REPS]; CHECKS],
    mu: [K; REPS],
    extras: [[u64; AUX * 64]; REPS],
    data: usize,
}
impl Lift {
    // Use associativity in K to contract the ring index before the
    // rank and slot indices. The same row weights apply to every slot.
    fn matrices(&self, keys: &Keys, h: usize, end: &End) -> K {
        let mut total = ZERO;
        for (i, a) in self.alphas.iter().enumerate() {
            let start = i * STRIDE;
            let n = if i + 1 == self.alphas.len() {
                self.data - start
            } else {
                STRIDE
            };
            let m = &keys.matrices[&(i, a.len() / 8)];
            let v = m.apply(n, true, |r, _| {
                let j = start + r;
                (end.er[j % h] * end.ec[j / h]).0
            });
            for (j, (&u, x)) in a.iter().zip(v).enumerate() {
                total = total + u * K(x) * end.es[j % 8];
            }
        }
        total
    }

    // The dual slot map is linear over Q. Contract rings at the checked
    // sumcheck point first, then apply the map only to the 64 remaining
    // coordinates of each projection.
    fn at(self, w: &[F], count: usize, z_len: usize, h: usize, end: &End) -> K {
        let Self {
            beta,
            mu,
            extras,
            data,
            ..
        } = self;
        // One 32-byte lookup supplies all five limb projections. A sum
        // of 33 residues fits in 42 bits. Each of the first three lanes
        // also has room for a 12-bit piece of the fifth residue and all
        // its carries. No carry from a low lane can reach bit 42.
        const LOW: u64 = (1 << 42) - 1;
        let table: Vec<[[u64; 4]; 64]> = beta
            .iter()
            .map(|b| {
                from_fn(|x| {
                    let [a, b, c, d, e] = b.map(|v| reduce(v * x as u64));
                    [
                        a | ((e & 4095) << 42),
                        b | (((e >> 12) & 4095) << 42),
                        c | ((e >> 24) << 42),
                        d,
                    ]
                })
            })
            .collect();
        let mut row = [[0u64; 64]; REPS];
        let mut acc = [[[0u64; 16]; 64]; REPS];
        let mut folded = [[ZERO; 64]; REPS];
        let mut pending = 0;
        let mut flush = |r: usize, row: &[[u64; 64]; REPS]| {
            let scale = end.er[r % h] * end.ec[r / h];
            let low = scale.0.map(|x| x & 0x3ffff);
            let high = scale.0.map(|x| x >> 18);
            for (dst, v) in acc.iter_mut().flatten().zip(row.iter().flatten()) {
                for j in 0..8 {
                    dst[j] += v * low[j];
                    dst[j + 8] += v * high[j];
                }
            }
            pending += 1;
            // 1024 products of a 36-bit and an 18-bit value fit in u64.
            if pending == 1024 || r + 1 == data + AUX {
                for (dst, v) in folded.iter_mut().flatten().zip(acc.iter_mut().flatten()) {
                    *dst = *dst
                        + K(from_fn(|j| {
                            red(reduce(v[j]) + mul(reduce(v[j + 8]), 1 << 18))
                        }));
                    *v = [0; 16];
                }
                pending = 0;
            }
        };
        let mut pos = 0;
        for (i, &weight) in w.iter().enumerate() {
            let mut v = weight;
            let digits = if i < count * C {
                10
            } else if i < w.len() - z_len {
                3
            } else {
                5
            };
            for digit in 0..digits {
                use core::arch::wasm32::*;
                let mut sums = [[u64x2_splat(0); 2]; 3];
                for ((&x, limbs), acc) in v.0.iter().zip(table.chunks_exact(11)).zip(&mut sums) {
                    let limbs: &[[[u64; 4]; 64]; 11] = limbs.try_into().unwrap();
                    for k in 0..11 {
                        let add = &limbs[k][((x >> (6 * k)) & 63) as usize];
                        // Both loads are within the four-word table entry.
                        unsafe {
                            acc[0] = u64x2_add(acc[0], v128_load(add.as_ptr().cast()));
                            acc[1] = u64x2_add(acc[1], v128_load(add.as_ptr().add(2).cast()));
                        }
                    }
                }
                let sum = |i: usize| u64x2_add(sums[0][i], u64x2_add(sums[1][i], sums[2][i]));
                let [a, b, c, d]: [u64; 4] = unsafe { std::mem::transmute([sum(0), sum(1)]) };
                let e = (a >> 42) + ((b >> 42) << 12) + ((c >> 42) << 24);
                for (dst, x) in row.iter_mut().zip([a & LOW, b & LOW, c & LOW, d, e]) {
                    dst[pos % 64] = reduce(x);
                }
                pos += 1;
                if pos % 64 == 0 {
                    flush(pos / 64 - 1, &row);
                }
                if digit + 1 < digits {
                    // 85 times a 61-bit value. The top four bits
                    // contribute multiples of 2^57 * 85 before reduction.
                    v = F(v.0.map(|x| {
                        let lo = (x & ((1 << 57) - 1)) * 85;
                        let hi = (x >> 57) * 85 + (lo >> 57);
                        crate::field::red(
                            (lo & ((1 << 57) - 1)) + ((hi & 15) << 57) + (hi >> 4) * 49663,
                        )
                    }))
                }
            }
            if i < count * C && (i + 1) % C == 0 {
                pos += BLIND * 64
            }
        }
        assert_eq!(pos + 64 * BLIND, 64 * data);
        for i in 0..AUX {
            for j in 0..REPS {
                row[j].copy_from_slice(&extras[j][i * 64..][..64]);
            }
            flush(data + i, &row);
        }
        let mut result = ZERO;
        for i in 0..64 {
            let mut basis = [0; 64];
            basis[i] = 1;
            let z = slots::<true>(basis)
                .into_iter()
                .zip(&end.es)
                .fold(ZERO, |sum, (a, &b)| sum + a * b);
            let value = folded.iter().zip(mu).fold(ZERO, |v, (a, b)| v + a[i] * b);
            result = result + z * value;
        }
        result
    }
}

type Gram = [i64; 64];
// For each column ||c||_1 = 50 bounds |g(zeta)| by 2500. Row tests
// sum at most 32 accepted columns, so |g(zeta)| <= 32*289 < 2^14.
// Each coefficient of g^k is bounded by the largest |g(zeta)|^k.
// Squaring up to g^4 therefore fits in i64 even in partial sums
// (64 * (32*289)^4 < 2^63). Only the last square needs wide products.
fn below(mut g: Gram, limit: u64) -> bool {
    // g is invariant under X -> 1/X. Terms i and k-i in a
    // coefficient of its square coincide, including the wrap sign.
    macro_rules! square {
        ($k:expr, $t:ty) => {{
            let k = $k;
            let mut v: $t = 0;
            for i in 0..(k + 1) / 2 {
                v += g[i] as $t * g[k - i] as $t;
            }
            for i in k + 1..(64 + k + 1) / 2 {
                v -= g[i] as $t * g[64 + k - i] as $t;
            }
            v *= 2;
            if k % 2 == 0 {
                v += (g[k / 2] as $t).pow(2) - (g[32 + k / 2] as $t).pow(2);
            }
            v
        }};
    }
    for _ in 0..2 {
        let mut sq = [0; 64];
        for k in 0..32 {
            sq[k] = square!(k, i64);
            if k > 0 {
                sq[64 - k] = -sq[k];
            }
        }
        g = sq;
    }
    let bound = (limit as u128).pow(8);
    let mut sum = 0;
    for k in 0..32 {
        let v = square!(k, i128).unsigned_abs();
        sum += if k == 0 { v } else { 2 * v };
        if sum > bound {
            return false;
        }
    }
    true
}
fn draw(tr: &blake3::Hasher, hop: Hop) -> Check<Vec<Slots>> {
    let mut base = blake3::Hasher::new();
    base.update(b"spliff/chal_c64/v2\0fold\0")
        .update(tr.finalize().as_bytes());
    for epoch in 0..256 {
        let mut total = [0; 64];
        let mut out = Vec::with_capacity(hop.m);
        for j in 0..hop.m {
            for attempt in 0..256 {
                let index = ((epoch << 14) | (attempt << 6) | j) as u32;
                let mut buf = [0; 512];
                base.clone()
                    .update(&index.to_le_bytes())
                    .finalize_xof()
                    .fill(&mut buf);
                let mut words = buf
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
                let mut perm: [usize; 64] = from_fn(|i| i);
                for m in (2..=64u32).rev() {
                    let lim = u32::MAX / m * m;
                    let x = words.find(|&v| v < lim).ok_or("challenge sampling")?;
                    perm.swap(m as usize - 1, (x % m) as usize);
                }
                let signs = u64::from_le_bytes(buf[504..].try_into().unwrap()).rotate_left(32);
                let mut a = [0i64; 64];
                for (k, &p) in perm[..40].iter().enumerate() {
                    let v = if k < 31 {
                        1
                    } else if k < 39 {
                        2
                    } else {
                        3
                    };
                    a[p] = if signs >> k & 1 == 0 { v } else { -v };
                }
                let mut g = [0; 64];
                for k in 0..32 {
                    let mut v = 0;
                    for i in k..64 {
                        v += a[i] * a[i - k]
                    }
                    for i in 0..k {
                        v -= a[i] * a[i + 64 - k]
                    }
                    g[k] = v;
                    if k > 0 {
                        g[64 - k] = -g[k];
                    }
                }
                if below(g, 289) {
                    for i in 0..64 {
                        total[i] += g[i]
                    }
                    out.push(slots::<false>(a.map(signed)));
                    break;
                }
            }
            if out.len() != j + 1 {
                return Err("challenge column");
            }
        }
        if below(total, hop.row_op) {
            return Ok(out);
        }
    }
    Err("challenge row")
}
struct End {
    er: Vec<K>,
    es: Vec<K>,
    ec: Vec<K>,
    mask: Vec<K>,
    coeff: K,
    claim: K,
}
impl Hop {
    fn reduce(self, t: &mut Wire, f: Form, offset: usize) -> Check<End> {
        let mut claim = f.target;
        let mut r = vec![];
        let mut mask = vec![];
        for i in 0..self.vars {
            let cubic = self.dz == 0 && i >= self.rows + 3;
            let at = t.read()?;
            let leading = t.read()?;
            let third = if cubic { t.read()? } else { ZERO };
            let x = t.coin("round", i);
            let b = x * (x - ONE);
            claim = at + x * (claim - at - at) + b * (leading + x * third);
            r.push(x);
            if !cubic {
                mask.push(x - ONE.scale((Q + 1) / 2))
            }
            mask.push(b);
        }
        let er = eq(&r[..self.rows]);
        let es = eq(&r[self.rows..self.rows + 3]);
        let ec = eq(&r[self.rows + 3..]);
        let mut coeff = ZERO;
        if offset != 0 {
            for (i, row) in f.q.iter().enumerate() {
                let j = i + offset;
                let w = er[j % self.h] * ec[j / self.h];
                for s in 0..8 {
                    coeff = coeff + row[s] * es[s] * w;
                }
            }
        } else {
            for (col, &u) in f.q.chunks(self.h).zip(&ec) {
                let mut v = ZERO;
                for s in 0..8 {
                    let mut d = Dot::default();
                    for (q, x) in col.iter().zip(&er) {
                        d.add(x, &q[s])
                    }
                    v = v + d.value() * es[s];
                }
                coeff = coeff + v * u;
            }
        }
        Ok(End {
            er,
            es,
            ec,
            mask,
            coeff,
            claim,
        })
    }
    fn equations(self, keys: &Keys, t: &Wire, cm: &[K], ev: &[K], e: End, a: Vec<Slots>) -> Form {
        let mut f = Form::new(self.next);
        f.bind(keys, t, self.id + 1, self.off, self.cm, cm);
        f.bind(keys, t, self.id + 2, self.off + self.cm, self.ev, ev);
        let b = t.coin("sumcheck endpoint", 0);
        f.target = f.target + b * e.claim;
        for (i, &x) in e.mask.iter().enumerate() {
            f.plane(
                self.off + (self.m * self.rank + i / 8) * PLANES,
                i % 8,
                b * x,
                PLANES,
            );
        }
        let alpha = t.alpha(self.id, self.rank);
        let mut adj = vec![[ZERO; 8]; self.n];
        keys.project(self.id, &alpha, &mut adj);
        let y = t.alpha(self.id + 3, 1);
        for (i, row) in adj.iter().enumerate() {
            for s in 0..8 {
                f.plane(
                    i * self.dz,
                    s,
                    row[s] + if i < self.h { y[s] * e.er[i] } else { ZERO },
                    self.dz,
                );
            }
        }
        for (j, freq) in a.iter().enumerate() {
            for s in 0..8 {
                for k in 0..self.rank {
                    f.plane(
                        self.off + (j * self.rank + k) * PLANES,
                        s,
                        ZERO - alpha[k * 8 + s] * freq[s],
                        PLANES,
                    );
                }
                f.plane(
                    self.off + self.cm + j * PLANES,
                    s,
                    b * e.coeff * e.ec[j] * e.es[s] - y[s] * freq[s],
                    PLANES,
                );
            }
        }
        f
    }
}

// Propagate the public per-ring squared norms, including the uniform
// blinds. Match Hop::bound's smallest covering variance on the 3/2 grid.
fn variance(rings: usize, hops: &[Hop]) -> Check<u64> {
    const SMALL: u64 = 64 * 42 * 42;
    const DIGIT: u64 = 64 * 74 * 74;
    let mut limits = vec![SMALL; rings];
    limits[rings - PLANES..].fill(DIGIT);
    for &h in hops {
        let mut sum = vec![0; h.n];
        for col in limits.chunks(h.h) {
            for (x, &a) in sum.iter_mut().zip(col) {
                *x += a
            }
        }
        sum[h.h..].fill(SMALL * h.m as u64);
        if h.dz == 0 {
            sum[h.h..h.h + h.maskrings].fill(DIGIT * h.m as u64);
            let need = (sum.iter().sum::<u64>() as u128 * h.row_op as u128 * 49).div_ceil(4);
            let mut min = 1u128 << 62;
            let mut a = 64;
            for _ in 0..=24 {
                let mut v = a;
                for _ in 0..=6 {
                    if v >= need {
                        min = min.min(v)
                    }
                    v = 4 * v + 64;
                }
                a = 9 * a + 64;
            }
            if min >= 1 << 62 || 196 * min >= (Q as u128 / 2).pow(2) {
                return Err("variance");
            }
            return Ok(min as u64);
        }
        limits = vec![DIGIT; h.next];
        for (i, &x) in sum.iter().enumerate() {
            let square = x * h.row_op;
            let mut root = square.isqrt();
            root += u64::from(root * root < square);
            for _ in 1..h.dz {
                root = (root + 8 * 74).div_ceil(BASE)
            }
            limits[(i + 1) * h.dz - 1] = root * root;
        }
        limits[h.off + h.cm - BLIND..h.off + h.cm].fill(SMALL);
        limits[h.next - BLIND..].fill(SMALL);
    }
    Err("no leaf")
}
fn response(buf: &[u8], n: usize, var: u64) -> Check<Vec<Slots>> {
    let (&k, mut bytes) = buf.split_first().ok_or("short Rice")?;
    if k > 40 {
        return Err("Rice k");
    }
    let mut acc = 0u64;
    let mut bits = 0;
    let mut zz = Vec::with_capacity(64 * n);
    let mut sum = 0;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut poly = [0; 64];
        for v in &mut poly {
            let mut q = 0;
            loop {
                if bits == 0 {
                    let (&x, b) = bytes.split_first().ok_or("short Rice")?;
                    bytes = b;
                    acc = x as u64;
                    bits = 8;
                }
                let ones = acc.trailing_ones() as u8;
                q += ones as u64;
                if q > 4096 {
                    return Err("Rice quotient");
                }
                bits -= ones;
                acc >>= ones;
                if bits != 0 {
                    bits -= 1;
                    acc >>= 1;
                    break;
                }
            }
            while bits < k {
                let (&x, b) = bytes.split_first().ok_or("Rice remainder")?;
                bytes = b;
                acc |= (x as u64) << bits;
                bits += 8;
            }
            let z = (q << k) | (acc & ((1 << k) - 1));
            acc >>= k;
            bits -= k;
            zz.push(z);
            let x = (z >> 1) as i64 ^ -((z & 1) as i64);
            let sq = x.unsigned_abs() as u128 * x.unsigned_abs() as u128;
            if sq > 196 * var as u128 {
                return Err("response coefficient");
            }
            sum += sq;
            *v = signed(x);
        }
        out.push(slots::<false>(poly));
    }
    if !bytes.is_empty() || acc != 0 || 3 * sum > 4 * zz.len() as u128 * var as u128 {
        return Err("response norm or EOF");
    }
    let max = *zz.iter().max().unwrap();
    let best = (0..=40u8)
        .filter(|&i| max >> i <= 4096)
        .min_by_key(|&i| zz.iter().map(|&x| x >> i).sum::<u64>() + i as u64 * zz.len() as u64);
    if best != Some(k) {
        return Err("noncanonical Rice");
    }
    Ok(out)
}
fn finish(keys: &Keys, t: &mut Wire, h: Hop, e: End, images: &[K], var: u64) -> Check<()> {
    let sent = t.image(h.m)?;
    let mut claim = ZERO;
    for (v, &x) in sent.chunks_exact(8).zip(&e.ec) {
        for &y in v {
            claim = claim + x * y
        }
    }
    if claim != e.claim {
        return Err("leaf claim");
    }
    let digest: [u8; 32] = t.take(32)?.try_into().unwrap();
    let z = response(t.buf, h.n, var)?;
    let mut b = [ZERO; 8];
    for s in 0..8 {
        let mut dot = Dot::default();
        for (row, r) in z[..h.h].iter().zip(&e.er) {
            dot.add(&row[s], r)
        }
        b[s] = dot.value() * e.es[s] * e.coeff;
        for (j, mask) in z[h.h..h.h + h.maskrings].chunks_exact(PLANES).enumerate() {
            if let Some(&w) = e.mask.get(8 * j + s) {
                let a = mask.iter().rev().fold(ZERO, |v, p| v.scale(BASE) + p[s]);
                b[s] = b[s] + a * w;
            }
        }
    }
    let mut c: Vec<_> = keys.matrices[&(h.id, h.rank)]
        .apply(h.n, false, |r, s| z[r][s].0)
        .into_iter()
        .map(K)
        .collect();
    let a = draw(t.tr.clone().update(&digest), h)?;
    for (j, freq) in a.iter().enumerate() {
        for s in 0..8 {
            b[s] = b[s] - freq[s] * sent[8 * j + s];
            for k in 0..h.rank {
                c[k * 8 + s] = c[k * 8 + s] - freq[s] * images[(j * h.rank + k) * 8 + s];
            }
        }
    }
    for x in c.iter().chain(&b) {
        for y in x.0 {
            t.tr.update(&y.to_le_bytes());
        }
    }
    if *t.tr.finalize().as_bytes() != digest {
        return Err("terminal hash");
    }
    Ok(())
}

pub fn verify(
    seed: &[u8; 32],
    img: &[u64],
    w: &[F],
    target: F,
    count: usize,
    len: usize,
    folded: usize,
    buf: &[u8],
) -> Check<usize> {
    let (rings, hops) = layout(count, len, folded)?;
    let mut tr = blake3::Hasher::new();
    tr.update(b"sparkprove/r36/cascade/v4\0").update(seed);
    let mut t = Wire { tr, buf };
    KEYS.with_borrow(|keys| {
        let mut prev: Option<(Hop, Vec<K>, Vec<K>, End, Vec<Slots>)> = None;
        for h in hops {
            let image = t.image(if h.dz == 0 { h.m * h.rank } else { 6 })?;
            let end = if let Some((p, cm, ev, end, a)) = prev.take() {
                let f = p.equations(keys, &t, &cm, &ev, end, a);
                let end = h.reduce(&mut t, f, 0)?;
                profile("cap fold");
                end
            } else {
                let (f, lift) = bridge(&mut t, rings, count, img, target)?;
                let mut e = h.reduce(&mut t, f, rings - PLANES)?;
                profile("cap first sumcheck");
                e.coeff = e.coeff + lift.matrices(keys, h.h, &e);
                profile("cap matrices");
                e.coeff = e.coeff + lift.at(w, count, folded, h.h, &e);
                profile("cap lift");
                e
            };
            if h.dz == 0 {
                finish(keys, &mut t, h, end, &image, variance(rings, &hops)?)?;
                return Ok(buf.len());
            }
            let ev = t.image(6)?;
            let a = draw(&t.tr, h)?;
            prev = Some((h, image, ev, end, a));
        }
        Err("missing leaf")
    })
}
