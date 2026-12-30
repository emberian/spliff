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

// Native forward/inverse for witness generation. The matrix below
// instead combines pairs of butterfly layers into four-term sums.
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
const STAGE: u32 = POLY + 7 * 256;
const OUTPUT: u32 = 2 + POLY + 3 * STAGE;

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
    reduce(t, terms, out, q, 7);
}
fn reduce(t: &mut TableSpec, mut terms: Vec<(u32, i8, u8)>, out: u32, q: u32, width: u32) {
    for j in 0..23 {
        terms.push((out + j, -1, j as u8));
    }
    for j in 0..width {
        weight(&mut terms, q + j, -(Q << j));
    }
    t.constraints.push(SparseRow::weighted(terms));
}

fn butterfly(stage: usize, i: usize) -> [(usize, i64); 4] {
    let stride = 64 >> (2 * stage);
    let group = 64 / stride + i / (4 * stride);
    let start = i - i % (4 * stride) + i % stride;
    let a = ZETAS[group] * if i & (2 * stride) == 0 { 1 } else { -1 };
    let b = ZETAS[group * 2 + (i / (2 * stride)) % 2] * if i & stride == 0 { 1 } else { -1 };
    let factors = [1, b, a, a * b];
    from_fn(|j| (start + j * stride, factors[j].rem_euclid(Q)))
}

fn transform() -> TableSpec {
    let mut t = table("ntt256", POLY + 4 * STAGE);
    let mut src = 2;
    for stage in 0..4 {
        let dst = 2 + POLY + stage as u32 * STAGE;
        for i in 0..256 {
            let terms = butterfly(stage, i).map(|(j, k)| (src + 23 * j as u32, k));
            constrain_dot(
                &mut t,
                terms,
                dst + 23 * i as u32,
                dst + POLY + 7 * i as u32,
            );
        }
        src = dst;
    }
    t
}

pub(super) fn write_transform(row: &mut Row, mut a: Poly) {
    for x in a {
        row.put(x as u64, 23);
    }
    for stage in 0..4 {
        let sums: Poly = from_fn(|i| dot(butterfly(stage, i).map(|(j, k)| (a[j], k))));
        a = sums.map(|s| s % Q);
        for x in a {
            row.put(x as u64, 23);
        }
        for x in sums {
            row.put((x / Q) as u64, 7);
        }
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

// For heterogeneous batches use one reusable scalar product table.
// Both operands are physical here. Only the public key side is pinned.
const KEY: u32 = 2 + 6 * 23;
const DIV: u32 = KEY + 5 * 23;
const PRODUCTS: u32 = DIV + 16;

// Each 46-bit product is exact in the link field. Fold it once using
// 2^23 = 2^13 - 1 modulo Q. The sum of five folded products is below
// 5 * 2^36, so a 16-bit quotient suffices even for all-one inputs.
const _: () = assert!(5 * (1i64 << 36) < (Q << 16) && Q == (1 << 23) - (1 << 13) + 1);

fn mixed() -> TableSpec {
    let mut t = table("ntt_product_mixed", PRODUCTS + 5 * 46 - 2);
    let mut terms = Vec::with_capacity(5 * 69 + 23 + 16 * 4);
    for j in 0..5 {
        let lo = PRODUCTS + 46 * j;
        for i in 0..23 {
            let hi = lo + 23 + i;
            terms.extend([(lo + i, 1, i as u8), (hi, 1, 13 + i as u8), (hi, -1, i as u8)]);
        }
    }
    reduce(&mut t, terms, 2 + 5 * 23, DIV, 16);
    t
}

fn write_mixed(row: &mut Row, rec: &Record, i: usize) {
    let factors = rec.key.factors(i);
    let products: [i64; 5] = from_fn(|j| {
        let v = rec.hat[j][i % 256];
        row.put(v as u64, 23);
        v * factors[j]
    });
    row.put(rec.hat[5 + i / 256][i % 256] as u64, 23);
    for k in factors {
        row.put(k as u64, 23);
    }
    let sum: i64 = products
        .iter()
        .map(|&p| (p & 0x7f_ffff) + (p >> 23) * 8191)
        .sum();
    row.put((sum / Q) as u64, 16);
    for p in products {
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
    let r = records.clone();
    let ntt = w.table(transform(), n * 9, move |i, row| {
        write_transform(row, r[i / 9].polys[i % 9])
    });
    let r = records.clone();
    if params.iter().all(|p| Arc::ptr_eq(&p.key, &params[0].key)) {
        let product = w.table(fixed(&params[0].key), n, move |i, row| {
            let rec = &r[i];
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
        });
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
        let product = w.table(mixed(), 1024 * n, move |i, row| {
            write_mixed(row, &r[i / 1024], i % 1024)
        });
        links.extend((0..5).map(|j| WireLink::Product {
            table: product,
            a: 2 + 23 * j,
            b: KEY + 23 * j,
            out: PRODUCTS + 46 * j,
            a_bits: 23,
            b_bits: 23,
        }));
        let mut copies = Vec::with_capacity(6 * 1024);
        for (i, rec) in params.iter().enumerate() {
            for j in 0..1024 {
                let p = (1024 * i + j) as u32;
                for (l, k) in rec.key.factors(j).into_iter().enumerate() {
                    links.push(Pin(Port(product, p, KEY + 23 * l as u32), 23, k as u64));
                }
                if i != 0 {
                    continue;
                }
                for l in 0..6 {
                    let poly = if l == 5 { 5 + j / 256 } else { l };
                    copies.push(Copy(
                        Port(ntt, poly as u32, OUTPUT + 23 * (j % 256) as u32),
                        Port(product, p, 2 + 23 * l as u32),
                        23,
                    ));
                }
            }
        }
        repeat_links(&mut copies, n, w);
        links.extend(copies);
    }
    ntt
}
