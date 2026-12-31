//! Apply the same forward transform to z, c and w. Equality in the
//! NTT domain determines w uniquely since the transform is invertible
//! and every input coefficient is constrained to [0, Q).
use super::*;

const ZETAS: Poly = {
    let mut values = [0; 256];
    let (mut i, mut z) = (0, 1);
    while i < 256 {
        values[(i as u8).reverse_bits() as usize] = z;
        z = z * 1753 % Q;
        i += 1;
    }
    values
};

// Native transforms for public-key expansion and signature verification.
pub(super) fn forward(mut a: Poly) -> Poly {
    let mut k = 1;
    for level in (0..8).rev() {
        let len = 1 << level;
        for chunk in a.chunks_exact_mut(2 * len) {
            let (l, r) = chunk.split_at_mut(len);
            for (x, y) in l.iter_mut().zip(r) {
                let t = ZETAS[k] * *y;
                (*x, *y) = ((*x + t) % Q, (*x - t) % Q);
            }
            k += 1;
        }
    }
    a.map(|x| x.rem_euclid(Q))
}

pub(super) fn inverse(mut a: Poly) -> Poly {
    let mut k = 256;
    for level in 0..8 {
        let len = 1 << level;
        for chunk in a.chunks_exact_mut(2 * len) {
            k -= 1;
            let (l, r) = chunk.split_at_mut(len);
            for (x, y) in l.iter_mut().zip(r) {
                (*x, *y) = ((*x + *y) % Q, (*y - *x) * ZETAS[k] % Q);
            }
        }
    }
    a.map(|x| (x * 8347681).rem_euclid(Q))
}

pub(super) struct Key {
    // Each row holds four A_hat polynomials and -NTT(2^13 t1).
    rows: Vec<Poly>,
}
impl Key {
    pub(super) fn new(pk: &[u8]) -> Self {
        let mut rows = Vec::with_capacity(20);
        for i in 0..4 {
            for j in 0..4 {
                let mut xof = Shake128::default()
                    .chain(&pk[..32])
                    .chain([j, i as u8])
                    .finalize_xof();
                rows.push(from_fn(|_| loop {
                    let mut bytes = [0; 4];
                    xof.read(&mut bytes[..3]);
                    let x = (u32::from_le_bytes(bytes) & 0x7fffff) as i64;
                    if x < Q {
                        break x;
                    }
                }));
            }
            rows.push(forward(from_fn(|k| {
                -8192 * unpack(&pk[32..], 256 * i + k, 10)
            })));
        }
        Self { rows }
    }
    fn factors(&self, i: usize) -> [i64; 5] {
        from_fn(|j| self.rows[5 * (i / 256) + j][i % 256])
    }
    pub(super) fn product(&self, hat: &[Poly], i: usize) -> i64 {
        self.factors(i)
            .iter()
            .zip(hat)
            .map(|(&k, p)| k * p[i % 256])
            .sum::<i64>()
            % Q
    }
}

const POLY: u32 = 23 * 256;
const OUTPUT: u32 = 2 + POLY;

// Reduce each public bit weight modulo Q before forming the integer sum.
// Even five 23-bit inputs contribute <115 Q. Seven quotient bits suffice,
// and no term needs a shift wider than the .srel format permits.
fn dot<const N: usize>(inputs: [(i64, i64); N]) -> i64 {
    let mut sum = 0;
    for (value, k) in inputs {
        for j in 0..23 {
            sum += ((k << j) % Q) * ((value >> j) & 1);
        }
    }
    sum
}
fn constrain_dot<const N: usize>(t: &mut TableSpec, inputs: [(u32, i64); N], out: u32, q: u32) {
    let mut terms = Vec::new();
    for (base, k) in inputs {
        for j in 0..23 {
            weight(&mut terms, base + j, (k << j) % Q);
        }
    }
    t.constraints.push(reduce(terms, out, q, 7));
}
fn reduce(mut terms: Vec<(u32, i8, u8)>, out: u32, q: u32, width: u32) -> SparseRow {
    for j in 0..23 {
        terms.push((out + j, -1, j as u8));
    }
    for j in 0..width {
        weight(&mut terms, q + j, -(Q << j));
    }
    SparseRow::weighted(terms)
}

// Output i evaluates at 1753^(2*BitRev8(i)+1). Consecutive outputs
// evaluate at x and -x, sharing their even and odd integer sums. Lift
// each 6-bit limb separately so all 256 terms fit a single reduction.
// Each half is < 128*(63+63+63+31)*Q. Bias only the difference by
// 2^15 Q, leaving both quotients unsigned and strictly below 2^16.
const _: () = assert!(128 * (3 * 63 + 31) < 1 << 15);
const BIAS: i64 = Q << 15;
static LIFTS: [[i64; 4]; 512] = {
    let mut powers = [[0; 4]; 512];
    let (mut i, mut x) = (0, 1i64);
    while i < 512 {
        powers[i] = [x, (x << 6) % Q, (x << 12) % Q, (x << 18) % Q];
        x = x * 1753 % Q;
        i += 1;
    }
    powers
};

fn transform() -> TableSpec {
    let mut t = table("ntt256", 2 * POLY + (16 + 8) * 256);
    t.constraints = (0..256u32)
        .into_par_iter()
        .map(|i| {
            let root = 2 * ((i as u8 & !1).reverse_bits() as usize) + 1;
            let mut terms = Vec::with_capacity(256 * 23 * 4 + 96);
            for j in 0..256 {
                let sign = if i & j as u32 & 1 == 0 { 1 } else { -1 };
                let factors = &LIFTS[(root * j) & 511];
                for bit in 0..23 {
                    let k = sign * factors[bit / 6];
                    weight(&mut terms, 2 + (23 * j + bit) as u32, k << (bit % 6));
                }
            }
            if i & 1 != 0 {
                weight(&mut terms, 1, BIAS);
            }
            reduce(terms, OUTPUT + 23 * i, OUTPUT + POLY + 16 * i, 16)
        })
        .collect();
    // Exclude a second quotient with r + Q in the 23-bit overlap.
    for i in 0..256 {
        coeff::canonical(&mut t, OUTPUT + 23 * i, OUTPUT + POLY + 16 * 256 + 8 * i);
    }
    t
}

pub(super) fn write_transform(row: &mut Row, a: &Poly) {
    for &x in a {
        row.put(x as u64, 23);
    }
    let mut sums = [0; 256];
    for (i, pair) in sums.chunks_exact_mut(2).enumerate() {
        let root = 2 * ((2 * i) as u8).reverse_bits() as usize + 1;
        let mut halves = [0i64; 2];
        for (j, &v) in a.iter().enumerate() {
            let [k0, k1, k2, k3] = LIFTS[(root * j) & 511];
            halves[j & 1] +=
                k0 * (v & 63) + k1 * ((v >> 6) & 63) + k2 * ((v >> 12) & 63) + k3 * (v >> 18);
        }
        let [even, odd] = halves;
        pair[0] = even + odd;
        pair[1] = BIAS + even - odd;
    }
    for x in sums {
        row.put((x % Q) as u64, 23);
    }
    for x in sums {
        row.put((x / Q) as u64, 16);
    }
    for x in sums {
        row.put(coeff::slack(x % Q) as u64, 8);
    }
}

const QUOT: u32 = 2 + 9 * POLY;
fn fixed(key: &Key) -> TableSpec {
    let mut t = table("ntt_product", QUOT - 2 + 7 * 1024);
    for i in 0..1024 {
        let terms = key.factors(i);
        constrain_dot(
            &mut t,
            from_fn::<_, 5, _>(|j| (2 + j as u32 * POLY + 23 * (i % 256) as u32, terms[j])),
            2 + 5 * POLY + 23 * i as u32,
            QUOT + 7 * i as u32,
        );
    }
    t
}

// Share the four z polynomials and c across all four outputs at a
// frequency. Contiguous frequency runs need only nine input copies.
const RUN: usize = 8;
pub(super) const RUNS: usize = 256 / RUN;
const DOTS: u32 = 4 * RUN as u32;
const KEY: u32 = 2 + 9 * 23 * RUN as u32;
const DIV: u32 = KEY + DOTS * 5 * 23;
const PRODUCTS: u32 = DIV + DOTS * 16;

// Each 46-bit product is exact in the link field. Fold it once using
// 2^23 = 2^13 - 1 modulo Q. The sum of five folded products is below
// 5 * 2^36, so a 16-bit quotient suffices even for all-one inputs.
const _: () = assert!(5 * (1i64 << 36) < (Q << 16) && Q == (1 << 23) - (1 << 13) + 1);

fn mixed() -> TableSpec {
    let mut t = table("ntt_product_mixed", PRODUCTS + DOTS * 5 * 46 - 2);
    for d in 0..DOTS {
        let mut terms = Vec::with_capacity(5 * 69 + 23 + 16 * 4);
        for j in 0..5 {
            let lo = PRODUCTS + 46 * (5 * d + j);
            for i in 0..23 {
                let hi = lo + 23 + i;
                terms.extend([
                    (lo + i, 1, i as u8),
                    (hi, 1, 13 + i as u8),
                    (hi, -1, i as u8),
                ]);
            }
        }
        t.constraints.push(reduce(
            terms,
            2 + 23 * (5 * RUN as u32 + d),
            DIV + 16 * d,
            16,
        ));
    }
    t
}

fn factors(key: &Key, start: usize, d: usize) -> [i64; 5] {
    key.factors((d / RUN) * 256 + start + d % RUN)
}

fn write_mixed(row: &mut Row, rec: &Record, start: usize) {
    for p in &rec.hat {
        for &x in &p[start..start + RUN] {
            row.put(x as u64, 23);
        }
    }
    let products: [[i64; 5]; DOTS as usize] = from_fn(|d| {
        let k = factors(&rec.key, start, d);
        from_fn(|j| {
            row.put(k[j] as u64, 23);
            k[j] * rec.hat[j][start + d % RUN]
        })
    });
    for values in &products {
        let sum: i64 = values
            .iter()
            .map(|&p| (p & 0x7f_ffff) + (p >> 23) * 8191)
            .sum();
        row.put((sum / Q) as u64, 16);
    }
    for &p in products.as_flattened() {
        row.put(p as u64, 46);
    }
}

pub(super) fn attach(
    w: &mut Witness,
    records: &Arc<Vec<Record>>,
    params: &[Parameters],
    links: &mut Vec<WireLink>,
) -> u16 {
    let n = params.len();
    let ntt = record_rows(
        w,
        transform(),
        n * 9,
        None,
        records,
        move |records, i, row| write_transform(row, &records[i / 9].polys[i % 9]),
    );
    if params.iter().all(|p| Arc::ptr_eq(&p.key, &params[0].key)) {
        let product = record_rows(
            w,
            fixed(&params[0].key),
            n,
            None,
            records,
            move |records, i, row| {
                let rec = &records[i];
                for p in &rec.hat {
                    for &x in p {
                        row.put(x as u64, 23);
                    }
                }
                for j in 0..1024 {
                    let k = rec.key.factors(j);
                    let sum = dot(from_fn::<_, 5, _>(|l| (rec.hat[l][j % 256], k[l])));
                    row.put((sum / Q) as u64, 7);
                }
            },
        );
        let first = links.len();
        for j in 0..9 {
            links.push(Copy(
                Port(ntt, j, OUTPUT),
                Port(product, 0, 2 + j * POLY),
                POLY as u16,
            ));
        }
        repeat_links(&mut links[first..], n, w);
    } else {
        let product = record_rows(
            w,
            mixed(),
            RUNS * n,
            None,
            records,
            move |records, i, row| write_mixed(row, &records[i / RUNS], (i % RUNS) * RUN),
        );
        for d in 0..DOTS {
            for j in 0..5 {
                links.push(WireLink::Product {
                    table: product,
                    a: 2 + 23 * (RUN as u32 * j + d % RUN as u32),
                    b: KEY + 23 * (5 * d + j),
                    out: PRODUCTS + 46 * (5 * d + j),
                    a_bits: 23,
                    b_bits: 23,
                });
            }
        }
        let first = links.len();
        for run in 0..RUNS as u32 {
            for poly in 0..9 {
                links.push(Copy(
                    Port(ntt, poly, OUTPUT + 23 * RUN as u32 * run),
                    Port(product, run, 2 + 23 * RUN as u32 * poly),
                    23 * RUN as u16,
                ));
            }
        }
        repeat_links(&mut links[first..], n, w);
        for (i, rec) in params.iter().enumerate() {
            for run in 0..RUNS {
                let mut data = [0; ((DIV - KEY) as usize).div_ceil(64)];
                let mut row = Row {
                    data: &mut data,
                    pos: 0,
                };
                for d in 0..DOTS as usize {
                    for k in factors(&rec.key, run * RUN, d) {
                        row.put(k as u64, 23);
                    }
                }
                for (j, word) in data.into_iter().enumerate() {
                    let wire = KEY + 64 * j as u32;
                    links.push(Pin(
                        Port(product, (RUNS * i + run) as u32, wire),
                        (DIV - wire).min(64) as u8,
                        word,
                    ));
                }
            }
        }
    }
    ntt
}
