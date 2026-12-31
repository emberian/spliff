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

// Each reduced bit weight lies in [0, Q), so N inputs sum to less
// than 23*N*Q. This takes 7 quotient bits for the key and 9 for radix 16.
const fn quotient_bits(n: usize) -> u32 {
    (23 * n).next_power_of_two().ilog2()
}

fn dot<const N: usize>(inputs: [(i64, i64); N]) -> i64 {
    let mut sum = 0;
    for (value, k) in inputs {
        for j in 0..23 {
            sum += ((k << j) % Q) * ((value >> j) & 1);
        }
    }
    sum
}
fn dot_constraint<const N: usize>(inputs: [(u32, i64); N], out: u32, q: u32) -> SparseRow {
    let mut terms = Vec::with_capacity(N * 23 * 3 + 64);
    for (base, k) in inputs {
        for j in 0..23 {
            weight(&mut terms, base + j, (k << j) % Q);
        }
    }
    reduce(terms, out, q, quotient_bits(N))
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

const MID: u32 = OUTPUT + POLY;
const DIV_BITS: u32 = quotient_bits(16);
const AUX: u32 = MID + POLY;
const STAGE_AUX: u32 = (DIV_BITS + 8) * 256;

#[derive(Clone, Copy)]
enum Stage {
    Columns,
    Rows,
}

impl Stage {
    // For i = 16*h + l, x = 1753^(2*BitRev8(i)+1) has x^16 independent
    // of l. First evaluate each column at x^16, then row h at x:
    // A(x) = sum_j x^j * sum_k a[16*k+j] * (x^16)^k.
    fn inputs(self, i: usize) -> [(usize, i64); 16] {
        let root = 2 * (i as u8).reverse_bits() as usize + 1;
        let (base, stride) = match self {
            Self::Columns => (i % 16, 16),
            Self::Rows => (i / 16 * 16, 1),
        };
        from_fn(|j| {
            let exponent = root * stride * j;
            // ZETAS holds the first 256 powers in bit-reversed order.
            let k = ZETAS[(exponent as u8).reverse_bits() as usize];
            (
                base + stride * j,
                if exponent & 256 == 0 { k } else { Q - k },
            )
        })
    }

    fn sums(self, a: &Poly) -> Poly {
        from_fn(|i| dot(self.inputs(i).map(|(j, k)| (a[j], k))))
    }
}

fn transform() -> TableSpec {
    let mut t = table("ntt256", AUX + 2 * STAGE_AUX - 2);
    for (stage, src, dst, aux) in [
        (Stage::Columns, 2, MID, AUX),
        (Stage::Rows, MID, OUTPUT, AUX + STAGE_AUX),
    ] {
        t.constraints
            .par_extend((0..256u32).into_par_iter().map(|i| {
                let inputs = stage
                    .inputs(i as usize)
                    .map(|(j, k)| (src + 23 * j as u32, k));
                dot_constraint(inputs, dst + 23 * i, aux + DIV_BITS * i)
            }));
        // Exclude an alternative quotient with r + Q in the 23-bit overlap.
        for i in 0..256 {
            coeff::canonical(&mut t, dst + 23 * i, aux + DIV_BITS * 256 + 8 * i);
        }
    }
    t
}

pub(super) fn write_transform(row: &mut Row, a: &Poly) {
    let columns = Stage::Columns.sums(a);
    let mid = columns.map(|x| x % Q);
    let rows = Stage::Rows.sums(&mid);
    let output = rows.map(|x| x % Q);
    for poly in [a, &output, &mid] {
        for &x in poly {
            row.put(x as u64, 23);
        }
    }
    for (sums, residues) in [(&columns, &mid), (&rows, &output)] {
        for &x in sums {
            row.put((x / Q) as u64, DIV_BITS as usize);
        }
        for &x in residues {
            row.put(coeff::slack(x) as u64, 8);
        }
    }
}

const QUOT: u32 = 2 + 9 * POLY;
fn fixed(key: &Key) -> TableSpec {
    let mut t = table("ntt_product", QUOT - 2 + 7 * 1024);
    for i in 0..1024 {
        let terms = key.factors(i);
        t.constraints.push(dot_constraint(
            from_fn::<_, 5, _>(|j| (2 + j as u32 * POLY + 23 * (i % 256) as u32, terms[j])),
            2 + 5 * POLY + 23 * i as u32,
            QUOT + 7 * i as u32,
        ));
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

#[test]
fn radix16_transform() {
    let t = transform();
    let terms: usize = t.constraints.iter().map(|r| r.coefficients().len()).sum();
    eprintln!("ntt256: {} wires, {terms} terms", t.num_wires);
    assert!(t.num_wires < 38_000 && terms < 780_000);
    assert!(t.constraints.iter().all(|r| r.folded_headroom_ok(1024)));
    let rings = (t.num_wires as usize).div_ceil(spliff_core::field::PM60_D);
    assert!(spliff_verify::b4_folded::panel_pack(rings, 4).unwrap() >= 3);

    let a = from_fn(|i| (Q - 1 - 32749 * i as i64).rem_euclid(Q));
    let row = super::tests::rebuild(&t, |r| write_transform(r, &a));
    for (bits, expected) in row[OUTPUT as usize..MID as usize]
        .chunks_exact(23)
        .zip(forward(a))
    {
        let value = bits.iter().rev().fold(0, |v, &b| 2 * v + i64::from(b));
        assert_eq!(value, expected);
    }

    // A(X) = X^16 - psi^16 gives a first column sum of exactly Q.
    // Replace MID[0]=0 by Q, decrement its quotient and compensate all
    // 16 second-stage quotients. Only the MID range check should fail.
    let mut a = [0; 256];
    a[0] = Q - ZETAS[8];
    a[16] = 1;
    let mut row = super::tests::rebuild(&t, |r| write_transform(r, &a));
    for j in 0..23 {
        row[MID as usize + j] = (Q >> j) & 1 != 0;
    }
    row[AUX as usize] = false;
    row[(AUX + 256 * DIV_BITS) as usize..][..8].fill(false);
    for i in 0..16 {
        row[(AUX + STAGE_AUX + i * DIV_BITS) as usize] = true;
    }
    assert!(!t.check_assignment(&row));
    let mut without_range = t;
    without_range.constraints.remove(256);
    assert!(without_range.check_assignment(&row));
}
