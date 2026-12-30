//! Verifier side of csrc/cap.cpp. The wire hashes decoded u64 coefficients,
//! including the seven nonconstant coordinates of each masked lift.
use crate::{
    field::{log, F, P},
    lift::{Layout, AUX, BLIND, LIMBS, QUOTIENT, STRIDE, WIDTH},
    profile,
    transcript::Check,
};
use std::{
    array::from_fn,
    cell::RefCell,
    collections::BTreeMap,
    ops::{Add, Mul, Sub},
};

use crate::q36::{mul, red, reduce, MASK, OMEGA, Q};
const BASE: u64 = 149;
const PLANES: usize = 5;
const REPS: usize = 5;
const CHECKS: usize = 3 * WIDTH;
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
    layouts: BTreeMap<(usize, usize, usize), Layout>,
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
    fn apply(&self, id: usize, alpha: &[K], weights: &[K], slots: &[K]) -> K {
        let m = &self.matrices[&(id, alpha.len() / 8)];
        let v = m.apply(weights.len(), true, |i, _| weights[i].0);
        let mut d = Dot::default();
        for (j, (&u, x)) in alpha.iter().zip(v).enumerate() {
            d.add(&(u * slots[j % 8]), &K(x));
        }
        d.value()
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
        k.layouts
            .entry((count, len, folded))
            .or_insert_with(|| Layout::new(count, len, folded));
        for i in 0..count {
            k.ensure_evaluated(i, STRIDE, 6)
        }
        k.ensure_evaluated(count, rings - AUX - PLANES - count * STRIDE, 7);
        for h in hops {
            k.ensure_evaluated(h.id, h.n, h.rank);
            if h.dz != 0 {
                k.ensure_evaluated(h.id + 1, h.cm, 6);
                k.ensure_evaluated(h.id + 2, h.ev, 6)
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
        for (j, row) in beta.iter_mut().enumerate() {
            row[rep] = t.coin("limb equation", rep * CHECKS + j).0[0];
        }
        for c in 0..3 {
            let b = |i: usize| beta[c * WIDTH + i][rep];
            let v = &mut extras[rep][c * (QUOTIENT + (WIDTH - 1) * 5)..];
            let modulus = digits(P);
            let z = digits(target.0[c]);
            for i in 0..LIMBS {
                lift[rep].0[0] = red(lift[rep].0[0] + mul(b(i), z[i]));
                for j in 0..QUOTIENT {
                    v[j] = red(v[j] + Q - mul(b(i + j), modulus[i]));
                }
            }
            for j in 0..WIDTH - 1 {
                let x = red(b(j + 1) + Q - mul(b(j), 85));
                for (k, p) in [1, 85, 7225, 614125, 4000000].into_iter().enumerate() {
                    v[QUOTIENT + 5 * j + k] = mul(x, p);
                }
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
    fn matrices(&self, keys: &Keys, layout: &Layout, h: usize, end: &End) -> K {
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
                let j = layout.order[start + r] as usize;
                (end.er[j % h] * end.ec[j / h]).0
            });
            for (j, (&u, x)) in a.iter().zip(v).enumerate() {
                total = total + u * K(x) * end.es[j % 8];
            }
        }
        total
    }

    // All planes of a tile have the same sumcheck row weight. Apply it
    // once to each limb of W. The column weight and the five projections
    // depend only on the plane and limb, independent of the row.
    fn at(self, w: &[F], layout: &Layout, h: usize, end: &End) -> K {
        let dual: [K; 64] = from_fn(|i| {
            let mut basis = [0; 64];
            basis[i] = 1;
            slots::<true>(basis)
                .into_iter()
                .zip(&end.es)
                .fold(ZERO, |v, (a, &b)| v + a * b)
        });
        let beta = self.beta.map(|row| {
            row.into_iter()
                .zip(self.mu)
                .fold(ZERO, |v, (a, b)| v + b.scale(a))
        });
        let mut total = ZERO;
        for tile in &layout.tiles {
            let coeff: [[K; LIMBS]; 3] = from_fn(|c| {
                from_fn(|j| {
                    tile.columns.iter().enumerate().fold(ZERO, |v, (k, &col)| {
                        v + end.ec[col] * beta[c * WIDTH + j + tile.plane + k]
                    })
                })
            });
            let rows = &end.er[tile.row..][..tile.rows];
            let src = &w[tile.first..][..tile.rows * 64];
            let packed = pack_rows(rows);
            let mut scratch = vec![[0; LIMBS]; packed.len()];
            for col in 0..64 {
                let mut dot = Dot::default();
                for c in 0..3 {
                    let sums = contract_limbs(&packed, src, col, c, &mut scratch);
                    for (s, a) in sums.into_iter().zip(&coeff[c]) {
                        dot.add(&s, a);
                    }
                }
                total = total + dual[col] * dot.value();
            }
        }
        for i in 0..AUX {
            let r = self.data + i;
            let mut dot = Dot::default();
            for j in 0..64 {
                let mut v = ZERO;
                for k in 0..REPS {
                    v = v + self.mu[k].scale(self.extras[k][64 * i + j]);
                }
                dot.add(&v, &dual[j]);
            }
            total = total + dot.value() * end.er[r % h] * end.ec[r / h];
        }
        total
    }
}

use core::arch::wasm32::*;

// Pairs of rows occupy alternating lanes. The three 12-bit pieces of
// each row weight fit signed i16. Even 1024 rows times 84 times 4095
// fit in a signed i32 accumulator.
type PackedRow = [v128; 6];
fn pack_rows(rows: &[K]) -> Vec<PackedRow> {
    assert!(rows.len() <= 1024);
    rows.chunks(2)
        .map(|pair| {
            from_fn(|i| {
                let v: [i16; 8] = from_fn(|j| {
                    let k = (i / 3) * 4 + j / 2;
                    ((pair.get(j % 2).unwrap_or(&ZERO).0[k] >> ((i % 3) * 12)) & 4095) as i16
                });
                unsafe { std::mem::transmute(v) }
            })
        })
        .collect()
}

#[inline(never)]
fn contract_limbs(
    rows: &[PackedRow],
    src: &[F],
    col: usize,
    c: usize,
    packed: &mut [[u32; LIMBS]],
) -> [K; LIMBS] {
    // Split each pair once. Accumulate two limbs at a time to keep
    // the twelve partial sums in registers during the row loop.
    debug_assert_eq!(packed.len(), rows.len());
    for (p, pair) in packed.iter_mut().zip(src.chunks(128)) {
        let x = digits(pair[col].0[c]);
        let y = digits(pair.get(col + 64).unwrap_or(&crate::field::ZERO).0[c]);
        for j in 0..LIMBS {
            p[j] = (x[j] | (y[j] << 16)) as u32;
        }
    }
    let mut out = [ZERO; LIMBS];
    for j in (0..LIMBS).step_by(2) {
        let mut a = [i32x4_splat(0); 6];
        let mut b = a;
        for (row, pair) in rows.iter().zip(packed.iter()) {
            let x = u32x4_splat(pair[j]);
            let y = u32x4_splat(pair[j + 1]);
            for k in 0..6 {
                a[k] = i32x4_add(a[k], i32x4_dot_i16x8(row[k], x));
                b[k] = i32x4_add(b[k], i32x4_dot_i16x8(row[k], y));
            }
        }
        for (u, dst) in [a, b].into_iter().zip(&mut out[j..]) {
            let a: [[u32; 4]; 6] = unsafe { std::mem::transmute(u) };
            *dst = K(from_fn(|j| {
                let v = |k: usize| a[j / 4 * 3 + k][j % 4] as u64;
                reduce(v(0) + (v(1) << 12) + (v(2) << 24))
            }));
        }
    }
    out
}

#[inline(always)]
fn digits(v: u64) -> [u64; LIMBS] {
    // The radix-85 pair table fits in 15 KiB and avoids dividing
    // each of the ten digits separately.
    const RADIX: u32 = 85 * 85;
    static PAIR: [[u8; 2]; RADIX as usize] = {
        let mut t = [[0; 2]; RADIX as usize];
        let mut i = 0;
        while i < RADIX as usize {
            t[i] = [(i % 85) as u8, (i / 85) as u8];
            i += 1;
        }
        t
    };
    const B: u64 = (RADIX * RADIX) as u64;
    let m = v / B;
    let hi = m / B;
    let four = |v: u32| [PAIR[(v % RADIX) as usize], PAIR[(v / RADIX) as usize]];
    let [[a, b], [c, d]] = four((v - m * B) as u32);
    let [[e, f], [g, h]] = four((m - hi * B) as u32);
    let [i, j] = PAIR[hi as usize];
    [a, b, c, d, e, f, g, h, i, j].map(u64::from)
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
        for (i, row) in f.q.iter().enumerate() {
            let j = i + offset;
            let w = er[j % self.h] * ec[j / self.h];
            for s in 0..8 {
                coeff = coeff + row[s] * es[s] * w;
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
    // Draw the previous fold's coefficients before reading any new
    // rounds. The claim only needs the images. Contract the three public
    // matrices at the checked point instead of projecting every row.
    fn equations(
        self,
        keys: &Keys,
        t: &mut Wire,
        cm: &[K],
        ev: &[K],
        e: End,
        a: Vec<Slots>,
        next: Hop,
    ) -> Check<End> {
        let ca = t.alpha(self.id + 1, 6);
        let ea = t.alpha(self.id + 2, 6);
        let b = t.coin("sumcheck endpoint", 0);
        let alpha = t.alpha(self.id, self.rank);
        let y = t.alpha(self.id + 3, 1);
        let mut f = Form::new(0);
        f.target = b * e.claim;
        for (&v, &w) in ca.iter().zip(cm).chain(ea.iter().zip(ev)) {
            f.target = f.target + v * w;
        }
        let mut end = next.reduce(t, f, 0)?;
        let rings: Vec<_> = (0..self.next)
            .map(|i| end.er[i % next.h] * end.ec[i / next.h])
            .collect();
        let (z, images) = rings.split_at(self.off);
        let (cm, ev) = images.split_at(self.cm);
        let plane = |chunk: &[K]| chunk.iter().rev().fold(ZERO, |v, &x| v.scale(BASE) + x);
        let z: Vec<_> = z.chunks_exact(self.dz).map(plane).collect();
        let es = &end.es;
        let mut v = keys.apply(self.id, &alpha, &z, es)
            + keys.apply(self.id + 1, &ca, cm, es)
            + keys.apply(self.id + 2, &ea, ev, es);
        let mut d = Dot::default();
        for (x, r) in z[..self.h].iter().zip(&e.er) {
            d.add(x, r);
        }
        let mut inner = Dot::default();
        let mut cross = Dot::default();
        for s in 0..8 {
            inner.add(&y[s], &es[s]);
            cross.add(&e.es[s], &es[s]);
        }
        v = v + d.value() * inner.value();
        let eval = b * e.coeff * cross.value();
        let m = self.m * self.rank * PLANES;
        for (j, mask) in e.mask.chunks(8).enumerate() {
            let mut dot = Dot::default();
            for (x, y) in mask.iter().zip(es) {
                dot.add(x, y);
            }
            v = v + b * dot.value() * plane(&cm[m + j * PLANES..][..PLANES]);
        }
        let alpha: Vec<_> = alpha
            .iter()
            .enumerate()
            .map(|(i, &x)| x * es[i % 8])
            .collect();
        let y: Slots = from_fn(|s| y[s] * es[s]);
        for (j, freq) in a.iter().enumerate() {
            for k in 0..self.rank {
                let mut d = Dot::default();
                for (x, y) in alpha[8 * k..].iter().zip(freq) {
                    d.add(x, y);
                }
                v = v - d.value() * plane(&cm[(j * self.rank + k) * PLANES..][..PLANES]);
            }
            let mut d = Dot::default();
            for (x, y) in y.iter().zip(freq) {
                d.add(x, y);
            }
            v = v + (eval * e.ec[j] - d.value()) * plane(&ev[j * PLANES..][..PLANES]);
        }
        end.coeff = v;
        Ok(end)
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
    tr.update(b"sparkprove/r36/cascade/v5\0").update(seed);
    let mut t = Wire { tr, buf };
    KEYS.with_borrow(|keys| {
        let mut prev: Option<(Hop, Vec<K>, Vec<K>, End, Vec<Slots>)> = None;
        for h in hops {
            let image = t.image(if h.dz == 0 { h.m * h.rank } else { 6 })?;
            let end = if let Some((p, cm, ev, end, a)) = prev.take() {
                let end = p.equations(keys, &mut t, &cm, &ev, end, a, h)?;
                profile("cap fold");
                end
            } else {
                let (f, lift) = bridge(&mut t, rings, count, img, target)?;
                let mut e = h.reduce(&mut t, f, rings - PLANES)?;
                profile("cap first sumcheck");
                let layout = &keys.layouts[&(count, len, folded)];
                e.coeff = e.coeff + lift.matrices(keys, layout, h.h, &e);
                profile("cap matrices");
                e.coeff = e.coeff + lift.at(w, layout, h.h, &e);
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
