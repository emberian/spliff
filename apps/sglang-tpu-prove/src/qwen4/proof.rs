//! A joint bit, circuit and linear opening for the two-layer integer layout.
//! The verifier constructs the gate list and contracts its transpose at
//! the transcript point. No gate coefficients or cell values are on the wire.
use crate::{
    contract::{self, Point},
    descriptor::{BLOCK_BITS as H, KEY_LABEL, ROOT_LABEL, TRACE_LABEL},
    field::{eq, log, F, ONE, ZERO},
    metal::{self, Table},
    ntt::{hide, Key, BLIND, C, D},
    outer::{self, cm_digits, digits, Batch, Form, GramBin1Extra, LinearMask, Root, RADIX},
    positive_cone::Cone,
    protocol::{self, Blinds, Mix},
    q4_circuit::{Circuit, TILE},
    sumcheck::{self as sc, Rounds},
    terminal,
    transcript::{Check, Coins, Tape},
};

const J: usize = 1024;
const AUX: &str = "qwen4/text/Gram Bin1 masks/v2";
const EVALUATIONS: &str = "column evaluations";
pub const MAX_PROOF: usize = 300 * 1024;

struct Shape {
    k: usize,
    n: usize,
    products: usize,
    bit_mask: usize,
    product_mask: usize,
    linear_mask: usize,
}

impl Shape {
    fn new(c: &Cone) -> Self {
        let k = c.bits.div_ceil(H);
        let n = k * H;
        let products = c.products.len() + n / 64 + 2;
        let bit_mask = 8192 + n / J * D;
        let product_mask = bit_mask + Blinds::size(n + 2);
        let linear_mask = product_mask + Blinds::size(products);
        Self {
            k,
            n,
            products,
            bit_mask,
            product_mask,
            linear_mask,
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub fn prepare(c: &Cone) -> Check<()> {
    use crate::ntt::RootKey;
    let s = Shape::new(c);
    let root = |label, size: usize| {
        let n = size.next_multiple_of(4 * D) + BLIND;
        RootKey::verifier(label, n);
        n
    };
    let mask = |base, n| base + 24 * log(n) + 12;
    let mut folded = H + BLIND;
    Key::verifier(KEY_LABEL, folded);
    let mut len = root(ROOT_LABEL, 4 * C)
        + root(TRACE_LABEL, (s.k - 1) * 4 * C)
        + root(AUX, mask(s.linear_mask, s.n))
        + root(EVALUATIONS, s.k * 12 * D)
        + 2 * folded;
    let mut count = 3;
    for hop in 2..=4 {
        if hop == 4 && !outer::extra_folds(len) {
            break;
        }
        let (key, label, h, k) = outer::hop_shape(len, hop);
        folded = h + BLIND;
        let fold_key = Key::verifier(key, folded);
        len = root(label, mask(4 * C * k, h * k)) + root(EVALUATIONS, k * 12 * D) + 2 * folded;
        if hop == 4 || (hop == 3 && !outer::extra_folds(len)) {
            fold_key.a.columns();
        }
        count += 2;
    }
    crate::cap::prepare(count, len, folded)
}

fn challenges(r: &mut Coins, n: usize) -> Vec<F> {
    (0..n).map(|_| r.f()).collect()
}

// Each product has two linear factors. Aggregate corresponding rows of
// the Gram matrix with the same challenges used in the public transpose.
fn quadratic(
    tr: &mut Tape,
    c: &Cone,
    s: &Shape,
    bits: &[u32],
    gates: &[F],
    gb: &GramBin1Extra,
    mask: &Blinds,
) -> Check<(F, sc::End)> {
    let mut claim = ZERO;
    let mut table = None;
    if tr.is_proving() {
        let mut t = Table::new(s.products);
        let dst = t.data();
        let mut start = 0;
        for (gate, &weight) in c.gates.iter().zip(gates) {
            let end = gate.products as usize;
            for (pair, &(x, y, a)) in dst[start..end].iter_mut().zip(&c.products[start..end]) {
                *pair = [
                    weight.times(a.into()).times(c.values[x as usize].into()),
                    ONE.times(c.values[y as usize].into()),
                ];
            }
            start = end;
        }
        let height = s.n / 64;
        for (i, row) in bits.chunks_exact(height / 32).enumerate() {
            for (j, &word) in row.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let [a, b] = &mut dst[start + j * 32 + w.trailing_zeros() as usize];
                    *a += gb.ga[i];
                    *b += gb.gb[i];
                    w &= w - 1;
                }
            }
        }
        dst[s.products - 2] = [mask.u, ZERO];
        dst[s.products - 1] = [ZERO, mask.v];
        claim = dst[..s.products].iter().fold(ZERO, |v, &[x, y]| v + x * y)
            + mask.delta.scale(1 << log(s.products));
        table = Some(t);
    }
    let claim = tr.send(claim)?;
    let end =
        Rounds::new(tr, claim, s.products, &mask.mask, mask.delta).finish(s.products, table)?;
    Ok((claim, end))
}

// A cell is an unsigned little-endian span minus its public bias. Gather
// all uses before expanding (prover) or contracting (verifier) that span.
fn circuit_form(
    form: &mut Form,
    circuit: &Circuit,
    gates: &[F],
    point: &[F],
    mix: &Mix,
    linear: F,
) {
    let c = &circuit.cone;
    let mut cells = vec![ZERO; c.cells.len()];
    let lo = eq(&point[..log(TILE)]);
    let hi = eq(&point[log(TILE)..]);
    let (mut i, mut j) = (0, 0);
    for (gate, &weight) in c.gates.iter().zip(gates) {
        let w = linear * weight;
        form.v -= w.times(gate.constant.into());
        for &(x, k) in &c.linear[i..gate.linear as usize] {
            cells[x as usize] += w.times(k.into());
        }
        i = gate.linear as usize;
        let end = gate.products as usize;
        if j == end {
            continue;
        }
        let a = mix.a * weight;
        while j < end {
            let factor = a * hi[j / TILE];
            let stop = end.min((j / TILE + 1) * TILE);
            for &(x, _, k) in &c.products[j..stop] {
                cells[x as usize] += (factor * lo[j % TILE]).times(k.into());
                j += 1;
            }
        }
    }
    // Contract the high coordinates across positions before touching the
    // repeated right endpoints. Rebinding changes only the linear equations.
    let mut factors = vec![ZERO; circuit.right.rows.len()];
    for (&id, &h) in circuit.right.indices.iter().zip(&hi) {
        factors[id] += h;
    }
    for (row, h) in circuit.right.rows.iter().zip(factors) {
        let b = mix.b * h;
        for (&y, &l) in row.iter().zip(&lo) {
            cells[y as usize] += b * l;
        }
    }
    let mut column = 0;
    let mut sum = ZERO;
    for (cell, mut a) in c.cells.iter().zip(cells) {
        form.v += a.times(cell.bias.into());
        let (start, len) = (cell.start as usize, cell.bits as usize);
        if let Some(p) = form.point.as_mut() {
            let col = start / protocol::BIN1_BLOCK;
            let row = start % protocol::BIN1_BLOCK;
            if col != column {
                p.total += sum * p.cols[column];
                column = col;
                sum = ZERO;
            }
            if row + len <= protocol::BIN1_BLOCK {
                sum += a * p.window(row, len);
            } else {
                p.total += a * p.span(start, len);
            }
        } else {
            for dst in &mut form.t[start..start + len] {
                *dst += a;
                a += a;
            }
        }
    }
    if let Some(p) = form.point.as_mut() {
        p.total += sum * p.cols[column];
    }
}

fn bit_forms(
    form: &mut Form,
    s: &Shape,
    sr: &[F],
    br: &[F],
    bit: &Mix,
    seed: &[u8; 32],
    j: &[u32],
    gb: &GramBin1Extra,
) {
    if let Some(p) = form.point.as_mut() {
        let [triple, pair, bias] = crate::q4_adjoint::bitness(s.n as u64, sr, br, &p.r);
        form.v += bit.b * bias;
        p.total += bit.a * triple + bit.b * pair;
        let rows = eq(&p.r[..10]);
        let blocks = sc::dot(&gb.jb, &eq(&p.r[10..16]));
        #[cfg(target_arch = "wasm32")]
        use crate::simd::bin1_verifier_dot;
        #[cfg(not(target_arch = "wasm32"))]
        use crate::verifier::bin1_verifier_dot;
        p.total += gb.linear
            * blocks
            * sc::dot(&gb.jc, &eq(&p.r[log(H)..])[..s.k])
            * bin1_verifier_dot(seed, J, &gb.jy, &rows);
    } else {
        let a = eq(br);
        form.v += bit.b * a[..s.n].iter().copied().fold(ZERO, |x, y| x + y);
        let b = eq(sr);
        let proj = protocol::pull_projection(j, J, &gb.jy);
        for (i, col) in form.t.chunks_exact_mut(H).enumerate() {
            for (k, row) in col.chunks_exact_mut(J).enumerate() {
                let scale = gb.linear * gb.jc[i] * gb.jb[k];
                for (l, dst) in row.iter_mut().enumerate() {
                    let at = i * H + k * J + l;
                    *dst += a[at] * (bit.a * b[at] + bit.b) + scale * proj[l];
                }
            }
        }
    }
}

fn gram_form(form: &mut Form, extra: &mut Form, s: &Shape, r: &[F], mix: &Mix, gb: &GramBin1Extra) {
    let height = s.n / 64;
    let start = s.products - 2 - height;
    // Only this suffix belongs to Gram. Do not materialize the product
    // equality polynomial over the padded domain.
    let low = eq(&r[..8]);
    let high = eq(&r[8..]);
    let values: Vec<_> = (start..start + height)
        .map(|i| low[i % 256] * high[i / 256])
        .collect();
    let projected = form.point.as_ref().map(|p| {
        let low = eq(&p.r[..10]);
        let row: Vec<_> = values
            .chunks_exact(H / 64)
            .map(|chunk| sc::dot(&low, chunk))
            .collect();
        (row, eq(&p.r[10..]))
    });
    for i in 0..64 {
        let a = mix.a * gb.ga[i] + mix.b * gb.gb[i];
        let b = gb.linear * gb.lin[i];
        if let Some(p) = form.point.as_mut() {
            // Each row has k complete 1024-bit groups. Use global
            // indices even when a row straddles two data blocks.
            let (row, high) = projected.as_ref().unwrap();
            let at = i * s.k;
            for k in 0..s.k {
                p.total += high[at + k] * (a * row[k] + b);
            }
        } else {
            for (dst, &x) in form.t[i * height..(i + 1) * height].iter_mut().zip(&values) {
                *dst += a * x + b;
            }
            for j in 0..64 {
                let mut v = -gb.linear * gb.ga[i] * gb.gb[j];
                if i == j {
                    v -= b;
                }
                let off = 2 * (i * 64 + j);
                extra.t[off] = v;
                extra.t[off + 1] = v.scale(RADIX);
            }
        }
    }
}

pub struct Witness {
    pub blind: Vec<i64>,
    pub root_digits: Vec<i64>,
}

pub fn run(
    tr: &mut Tape,
    circuit: &Circuit,
    image: Vec<u64>,
    witness: Option<Witness>,
) -> Check<()> {
    let c = &circuit.cone;
    tr.seed("qwen4/text/two-layer-integer/v2");
    let s = Shape::new(c);
    let mut weights = Root::public(ROOT_LABEL, 4 * C, image);
    let mut cols = vec![];
    let mut bits = vec![];
    let mut online = vec![];
    let key = if tr.is_proving() {
        Key::new(KEY_LABEL, H + BLIND)
    } else {
        Key::verifier(KEY_LABEL, H + BLIND)
    };
    if tr.is_proving() {
        let w = witness.ok_or("missing opening")?;
        weights.data = w.root_digits.into();
        bits.resize(s.n / 32, 0u32);
        for (cell, &v) in c.cells.iter().zip(&c.values) {
            let x = (v + cell.bias) as u32;
            for b in 0..cell.bits {
                let at = (cell.start + b) as usize;
                bits[at / 32] |= ((x >> b) & 1) << (at % 32);
            }
        }
        cols.push(w.blind);
        for _ in 1..s.k {
            let mut blind = vec![];
            hide(&mut blind);
            cols.push(blind);
        }
        online = cm_digits(&metal::commit(&key, &bits[H / 32..], &cols[1..], None));
        for (col, data) in cols.iter_mut().zip(bits.chunks_exact(H / 32)) {
            let mut raw: Vec<_> = (0..H)
                .map(|i| i64::from((data[i / 32] >> (i % 32)) & 1))
                .collect();
            raw.append(col);
            *col = raw;
        }
    }
    let acts = Root::send(tr, TRACE_LABEL, 4 * C * (s.k - 1), online)?;
    let seed = tr.seed("qwen4/text/Bin1/1024/v2");
    let mut j = vec![];
    let mut aux = vec![];
    if tr.is_proving() {
        j = metal::projection(&seed, J);
        let (gram, proj) = metal::stats(&bits, J, &j, None);
        for x in gram {
            digits(&mut aux, x.into(), 2);
        }
        aux.extend(proj.into_iter().map(i64::from));
    }
    let mb = Blinds::new(tr, s.n + 2, &mut aux, true);
    let mq = Blinds::new(tr, s.products, &mut aux, false);
    let mask = LinearMask::append(tr, s.n, s.linear_mask, &mut aux);
    let root = Root::send(tr, AUX, mask.len(s.n), aux)?;
    let mut rng = tr.coins("qwen4/text/circuit and bitness/v2");
    let mut gb = GramBin1Extra {
        linear: ZERO,
        ga: challenges(&mut rng, 64),
        gb: challenges(&mut rng, 64),
        lin: challenges(&mut rng, 64),
        jc: challenges(&mut rng, s.k),
        jb: challenges(&mut rng, H / J),
        jy: challenges(&mut rng, D),
    };
    let sr = challenges(&mut rng, log(s.n + 2));
    let gates = eq(&challenges(&mut rng, log(c.gates.len())));
    let mut extra = Form::empty(if tr.is_proving() { 8192 } else { 0 });
    let bit_end = contract::bitness(tr, s.n, &bits, &sr, &mb.mask, mb.u, mb.v)?;
    let bit = protocol::tie(tr, &bit_end, s.n + 2, &mut extra, s.bit_mask, ZERO)?;
    let (claim, end) = quadratic(tr, c, &s, &bits, &gates, &gb, &mq)?;
    let linear = tr.coins("initial product claim").f();
    gb.linear = linear;
    let mix = protocol::tie(tr, &end, s.products, &mut extra, s.product_mask, linear)?;
    extra.v -= linear * claim;
    let mut form = Form::empty(if tr.is_proving() { s.n } else { 0 });
    if !tr.is_proving() {
        form.point = Some(Point::read(tr, s.n, protocol::BIN1_BLOCK, 1)?);
    }
    circuit_form(&mut form, circuit, &gates, &end.r, &mix, linear);
    bit_forms(&mut form, &s, &sr, &bit_end.r, &bit, &seed, &j, &gb);
    gram_form(&mut form, &mut extra, &s, &end.r, &mix, &gb);
    extra.gram_bin1 = Some(gb);
    let batch = Batch {
        key,
        cols,
        roots: vec![(1, weights), (s.k - 1, acts), (0, root)],
        mask,
        packed: None,
        extra,
    };
    let mut carry = batch.reduce(tr, form)?;
    for hop in 2..=4 {
        if hop == 4 && !outer::extra_folds(carry.len) {
            break;
        }
        carry = outer::digit_hop(tr, carry, hop)?;
    }
    terminal::open(tr, carry)
}
