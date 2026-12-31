//! Integer equations for a*b = q*p + r and digest = q*p + r.
//! Intermediate residues may be redundant. Canonical encodings are
//! enforced at every boundary that observes bits or compares values.
use super::*;
use num_integer::Integer;
use std::cell::OnceCell;

mod products;
use products::Products;

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Add,
    Mul,
    Square,
    Reduce,
    Pair(i8),
}

pub(super) fn put_nat(row: &mut Row<'_>, x: &Nat, width: usize) {
    assert!(x.bits() <= width as u64);
    let mut digits = x.iter_u64_digits();
    for i in (0..width).step_by(64) {
        row.put(digits.next().unwrap_or(0), (width - i).min(64));
    }
}

#[derive(zeroize::ZeroizeOnDrop)]
pub(super) struct Scratch {
    columns: Vec<i64>,
    values: Vec<[u64; 2]>,
}

// Prefix in bits: operands, residues, quotients, optional unreduced sums.
// Product hints follow the prefix, then the signed column carries.
#[derive(Clone)]
pub(super) struct Equation {
    name: String,
    prefix_bits: usize,
    op: Op,
    p: Vec<i64>,
    width: usize,
    result: usize,
    quotient: usize,
    qbits: usize,
    carries: usize,
    columns: usize,
    carry_bits: usize,
    hints: usize,
    products: Vec<Products>,
    bias: Nat,
}

impl Equation {
    fn new(name: String, op: Op, modulus: &Nat, bytes: usize) -> Self {
        let width = 8 * bytes;
        let pair = matches!(op, Op::Pair(_));
        let outputs = if pair { 2 } else { 1 };
        let result = match op {
            Op::Square => width,
            Op::Reduce => 512,
            Op::Pair(_) => 4 * width,
            _ => 2 * width,
        };
        let quotient = result + outputs * width;
        let qbits = match op {
            Op::Add => 1,
            Op::Reduce => 528 - width,
            _ => width,
        };
        let sums = quotient + outputs * qbits;
        let mut carries = sums;
        let operands: &[[usize; 2]] = match op {
            Op::Mul => &[[0, width]],
            Op::Square => &[[0, 0]],
            Op::Pair(_) => {
                carries += 2 * width;
                &[[0, 2 * width], [width, 3 * width], [sums, sums + width]]
            }
            _ => &[],
        };
        let prefix_bits = carries;
        let products: Vec<_> = operands
            .iter()
            .map(|&ports| {
                let plan = Products::new(width, ports, carries);
                carries = plan.end;
                plan
            })
            .collect();
        let mut p: Vec<_> = le(modulus, bytes)
            .chunks_exact(2)
            .map(|p| i64::from(u16::from_le_bytes([p[0], p[1]])))
            .collect();
        let (columns, carry_bits) = if op == Op::Add {
            (width / 32, 2)
        } else {
            // Balance the modulus digits. In particular 2^255-19
            // becomes just -19 and 2^15 at the two ends.
            for i in 0..p.len() - 1 {
                if p[i] >= 32768 {
                    p[i] -= 65536;
                    p[i + 1] += 1;
                }
            }
            // Each positive/negative part bounds its half of q*p.
            // Include every shifted leaf, input, bias and residue.
            // A bound B on the sum of digit weights also bounds the
            // next carry: (B * (2^16 - 1) + B) / 2^16 = B.
            let bound = [1, -1]
                .map(|sign| p.iter().map(|v| (v * sign).max(0)).sum::<i64>())
                .into_iter()
                .max()
                .unwrap()
                + products.iter().map(Products::column_bound).sum::<i64>()
                + 3;
            let bits = (bound.ilog2() + 2) as usize;
            (if op == Op::Reduce { 33 } else { width / 8 }, bits)
        };
        let hints = carries
            + outputs * (columns - 1) * carry_bits
            + if pair { 2 * (width / 32 - 1) } else { 0 };
        Self {
            name,
            op,
            p,
            width,
            result,
            quotient,
            qbits,
            carries,
            columns,
            carry_bits,
            hints,
            products,
            bias: if op == Op::Pair(-1) {
                modulus * modulus
            } else {
                Nat::default()
            },
            prefix_bits,
        }
    }

    pub(super) fn stride(&self) -> usize {
        self.prefix_bits.div_ceil(64)
    }

    // Keep only the inputs of the deterministic integer expansion. A single
    // immutable plan serves all rows, including unaligned replay batches.
    fn emit(&self, c: &Circuit, prefix: impl FnOnce(&mut Row<'_>)) -> Port {
        let row = c.append(
            &self.name,
            || self.matrix(),
            |batch| {
                batch.equation.get_or_insert_with(|| self.clone());
                let start = batch.rows.len();
                batch.rows.resize(start + self.stride(), 0);
                let mut out = Row {
                    data: &mut batch.rows[start..],
                    pos: 0,
                };
                prefix(&mut out);
                assert_eq!(out.pos, self.prefix_bits);
            },
        );
        if row.1 == 0 {
            for plan in &self.products {
                plan.links(row.0, &mut c.edges.borrow_mut());
            }
        }
        row
    }

    pub(super) fn scratch(&self) -> Scratch {
        let outputs = if matches!(self.op, Op::Pair(_)) { 2 } else { 1 };
        Scratch {
            columns: vec![0; self.columns * outputs],
            values: Vec::with_capacity(
                self.products
                    .iter()
                    .map(Products::scratch_len)
                    .max()
                    .unwrap_or(0),
            ),
        }
    }

    pub(super) fn expand(&self, scratch: &mut Scratch, src: &[u64], hints: &mut Row<'_>) {
        let Scratch { columns, values } = scratch;
        columns.fill(0);
        hints.data[..self.stride()].copy_from_slice(&src[..self.stride()]);
        hints.pos = self.prefix_bits;
        for (i, plan) in self.products.iter().enumerate() {
            let mut parts = [0; 48];
            plan.write(&mut parts[..self.columns], hints, values);
            for (chunk, weight) in columns.chunks_exact_mut(self.columns).zip(self.weights(i)) {
                for (column, part) in chunk.iter_mut().zip(parts) {
                    *column += i64::from(weight) * part;
                }
            }
        }
        assert_eq!(hints.pos, self.carries);
        self.write_carries(columns, hints)
            .expect("inconsistent field operation");
    }

    // ac ± bd and (a+b)(c+d) - ac - bd.
    fn weights(&self, product: usize) -> [i8; 2] {
        match self.op {
            Op::Pair(sign) => [[1, -1], [sign, -1], [0, 1]][product],
            _ => [1, 0],
        }
    }

    fn write_carries(
        &self,
        columns: &mut [i64],
        hints: &mut Row<'_>,
    ) -> std::result::Result<(), &'static str> {
        let width = self.width;
        if self.op == Op::Add {
            let q = hints.data[self.quotient / 64] as i64;
            self.add_carries(hints, 0, self.result, Some(q))?;
        } else {
            for (side, chunk) in columns.chunks_exact_mut(self.columns).enumerate() {
                let digit = |bit: usize| (hints.data[bit / 64] >> (bit % 64) & 65535) as i64;
                let q = self.quotient + side * self.qbits;
                let r = self.result + side * width;
                for (i, &p) in self.p.iter().enumerate() {
                    chunk[i] -= digit(r + 16 * i);
                    if p != 0 {
                        for j in 0..self.qbits / 16 {
                            chunk[i + j] -= p * digit(q + 16 * j);
                        }
                    }
                }
                if self.op == Op::Reduce {
                    for (i, column) in chunk[..32].iter_mut().enumerate() {
                        *column += digit(16 * i);
                    }
                }
                if side == 0 {
                    for (i, x) in self.bias.iter_u32_digits().enumerate() {
                        chunk[2 * i] += i64::from(x & 65535);
                        chunk[2 * i + 1] += i64::from(x >> 16);
                    }
                }
                let mut carry = 0;
                for (i, &column) in chunk.iter().enumerate() {
                    carry += column;
                    if carry & 65535 != 0 {
                        return Err("arithmetic column residue not divisible by 2^16");
                    }
                    carry >>= 16;
                    if i + 1 < self.columns {
                        if carry.abs() >= 1 << (self.carry_bits - 1) {
                            return Err("arithmetic carry out of range");
                        }
                        hints.put(carry as u64 & ((1 << self.carry_bits) - 1), self.carry_bits);
                    }
                }
                if carry != 0 {
                    return Err("arithmetic final carry nonzero");
                }
            }
            if matches!(self.op, Op::Pair(_)) {
                for side in 0..2 {
                    self.add_carries(
                        hints,
                        side * 2 * width,
                        self.quotient + (2 + side) * width,
                        None,
                    )?;
                }
            }
        }
        assert_eq!(hints.pos, self.hints);
        Ok(())
    }

    fn add_carries(
        &self,
        hints: &mut Row<'_>,
        a: usize,
        r: usize,
        q: Option<i64>,
    ) -> std::result::Result<(), &'static str> {
        let mut carry = 0;
        for k in 0..self.width / 32 {
            let word =
                |base: usize| (hints.data[base / 64 + k / 2] >> (32 * (k % 2))) as u32 as i64;
            let p = self.p[2 * k] + (self.p[2 * k + 1] << 16);
            carry += word(a) + word(a + self.width) - word(r) - q.unwrap_or(0) * p;
            if carry as u32 != 0 {
                return Err("arithmetic addition residue not divisible by 2^32");
            }
            carry >>= 32;
            if k + 1 < self.width / 32 {
                if q.is_some() {
                    hints.put(carry as u64 & 3, 2);
                } else {
                    hints.put(carry as u64, 1);
                }
            }
        }
        if carry != 0 {
            return Err("arithmetic final carry nonzero");
        }
        Ok(())
    }

    fn matrix(&self) -> TableSpec {
        let mut t = table("", self.hints as u32);
        let width = self.width;
        if self.op == Op::Add {
            self.add_matrix(&mut t, 0, self.result, self.carries, true);
            return t;
        }
        let outputs = if matches!(self.op, Op::Pair(_)) { 2 } else { 1 };
        let mut columns = vec![vec![]; self.columns * outputs];
        for (i, plan) in self.products.iter().enumerate() {
            let mut parts = vec![vec![]; self.columns];
            plan.constrain(&mut t, &mut parts);
            for (chunk, weight) in columns.chunks_exact_mut(self.columns).zip(self.weights(i)) {
                if weight != 0 {
                    for (column, part) in chunk.iter_mut().zip(&parts) {
                        column.extend(part.iter().map(|&(w, c, s)| (w, c * weight, s)));
                    }
                }
            }
        }
        // No carry leaves the last column. Telescoping therefore gives
        // exact equality over Z, including the bias on the real part.
        for (index, mut terms) in columns.into_iter().enumerate() {
            let (side, k) = (index / self.columns, index % self.columns);
            let q = self.quotient + side * self.qbits;
            let r = self.result + side * width;
            if k < self.p.len() {
                terms.extend((0..16).map(|j| ((2 + r + 16 * k + j) as u32, -1, j as u8)));
            }
            if self.op == Op::Reduce && k < 32 {
                terms.extend((0..16).map(|j| ((2 + 16 * k + j) as u32, 1, j as u8)));
            }
            if side == 0 {
                terms.extend(
                    (0..16)
                        .filter(|j| self.bias.bit((16 * k + j) as u64))
                        .map(|j| (1, 1, j as u8)),
                );
            }
            for i in (k + 1).saturating_sub(self.qbits / 16)..=k.min(self.p.len() - 1) {
                let p = self.p[i];
                for b in [0, 6, 12] {
                    let v = (p.signum() * ((p.abs() >> b) & 63)) as i8;
                    if v != 0 {
                        terms.extend(
                            (0..16).map(|a| ((2 + q + 16 * (k - i) + a) as u32, -v, (a + b) as u8)),
                        );
                    }
                }
            }
            let start = self.carries + side * (self.columns - 1) * self.carry_bits;
            carries(&mut terms, k, self.columns, start, self.carry_bits, 16);
            t.constraints.push(SparseRow::weighted(terms));
        }
        if outputs == 2 {
            let start = self.carries + outputs * (self.columns - 1) * self.carry_bits;
            for i in 0..2 {
                self.add_matrix(
                    &mut t,
                    i * 2 * width,
                    self.quotient + (2 + i) * width,
                    start + i * (width / 32 - 1),
                    false,
                );
            }
        }
        t
    }

    fn add_matrix(&self, t: &mut TableSpec, a: usize, r: usize, start: usize, modular: bool) {
        for k in 0..self.width / 32 {
            let mut terms = Vec::with_capacity(132);
            for (base, c) in [(a, 1), (a + self.width, 1), (r, -1)] {
                terms.extend((0..32).map(|j| ((2 + base + 32 * k + j) as u32, c, j as u8)));
            }
            if modular {
                let p = self.p[2 * k] + (self.p[2 * k + 1] << 16);
                for j in 0..32 {
                    if p.abs() >> j & 1 != 0 {
                        terms.push(((2 + self.quotient) as u32, -p.signum() as i8, j));
                    }
                }
            }
            carries(
                &mut terms,
                k,
                self.width / 32,
                start,
                if modular { 2 } else { 1 },
                32,
            );
            t.constraints.push(SparseRow::weighted(terms));
        }
    }
}

fn carries(
    terms: &mut Vec<(u32, i8, u8)>,
    k: usize,
    columns: usize,
    start: usize,
    bits: usize,
    radix: usize,
) {
    for (index, shift, sign) in [(k, radix, -1i8), (k.wrapping_sub(1), 0, 1)] {
        if index < columns - 1 {
            for j in 0..bits {
                let coeff = if bits > 1 && j + 1 == bits {
                    -sign
                } else {
                    sign
                };
                terms.push((
                    (2 + start + index * bits + j) as u32,
                    coeff,
                    (j + shift) as u8,
                ));
            }
        }
    }
}

pub(crate) struct Field<'a> {
    pub c: &'a Circuit,
    pub p: Nat,
    pub n: usize,
    prefix: &'static str,
    canonical: String,
    values: RefCell<Vec<Nat>>,
    constants: RefCell<HashMap<Nat, (Port, usize)>>,
    add: Equation,
    mul: Equation,
    square: OnceCell<Equation>,
    reduce: Equation,
    pair: OnceCell<Equation>,
}
#[derive(Clone, Copy)]
pub(crate) struct F<'a> {
    pub f: &'a Field<'a>,
    pub port: Port,
    index: usize,
}
impl<'a> Field<'a> {
    pub fn new(c: &'a Circuit, prefix: &'static str, p: Nat, n: usize) -> Self {
        Self {
            c,
            prefix,
            pair: OnceCell::new(),
            canonical: format!("{prefix}_canonical"),
            n,
            add: Equation::new(format!("{prefix}_add"), Op::Add, &p, n),
            mul: Equation::new(format!("{prefix}_mul"), Op::Mul, &p, n),
            square: OnceCell::new(),
            reduce: Equation::new(format!("{prefix}_reduce"), Op::Reduce, &p, n),
            p,
            values: RefCell::default(),
            constants: RefCell::default(),
        }
    }
    pub fn from_port(&self, port: Port, x: Nat) -> F<'_> {
        let mut values = self.values.borrow_mut();
        // Shape-only compilation needs the port and the fixed constant
        // cache, but no field trace. Use one zero for every scratch value.
        if self.c.signatures == Signatures::Relation {
            if values.is_empty() {
                values.push(Nat::default());
            }
            return F {
                f: self,
                index: 0,
                port,
            };
        }
        let index = values.len();
        values.push(x);
        F {
            f: self,
            index,
            port,
        }
    }
    pub fn var(&self, x: Nat) -> F<'_> {
        let mut data = [0; 6];
        put_nat(
            &mut Row {
                data: &mut data,
                pos: 0,
            },
            &x,
            8 * self.n,
        );
        let port = self.c.words(
            &self.canonical,
            || {
                let mut t = table("", (8 * self.n) as u32);
                canonical(&mut t, 2, (8 * self.n) as u32, &self.p);
                t
            },
            &data[..self.n / 8],
        );
        self.from_port(port, x)
    }
    pub fn constant(&self, x: Nat) -> F<'_> {
        if let Some(&(port, index)) = self.constants.borrow().get(&x) {
            return F {
                f: self,
                port,
                index,
            };
        }
        let a = self.var(x.clone());
        self.c.pin(a.port, &le(&x, self.n));
        self.constants.borrow_mut().insert(x, (a.port, a.index));
        a
    }
    pub fn k(&self, x: u64) -> F<'_> {
        self.constant(Nat::from(x))
    }
    pub fn reduce(&self, bytes: &[u8; 64]) -> (Port, F<'_>) {
        let x = Nat::from_bytes_le(bytes);
        let (q, r) = x.div_rem(&self.p);
        let row = self.reduce.emit(self.c, |out| {
            out.bytes(bytes);
            put_nat(out, &r, self.reduce.width);
            put_nat(out, &q, self.reduce.qbits);
        });
        let out = self.var(r);
        self.c
            .copy(at(row, self.reduce.result), out.port, 8 * self.n);
        (row, out)
    }
}
impl<'a> F<'a> {
    pub fn val(self) -> Nat {
        self.f.values.borrow()[self.index].clone()
    }
    pub fn bytes(self) -> Vec<u8> {
        le(&self.f.values.borrow()[self.index], self.f.n)
    }
    pub fn eq(self, b: Self) {
        // Also fail capture early on an unsatisfied equality. The edge
        // is emitted unconditionally and checked by the link argument.
        if self.f.values.borrow()[self.index] != b.f.values.borrow()[b.index] {
            self.f.c.fail("signature equation mismatch");
        }
        self.f.c.copy(self.port, b.port, 8 * self.f.n);
    }
    pub fn canonical(self) {
        self.eq(self.f.var(self.val()));
    }
    pub fn inv(self) -> Self {
        let x = self.f.var(self.val().modinv(&self.f.p).unwrap_or_default());
        (self * x).eq(self.f.k(1));
        x
    }
    pub fn sq(self) -> Self {
        self * self
    }
    // A separate table pays off for long chains of squares. Keep the
    // existing multiplication table for callers with only a few squares.
    pub fn symmetric_square(self) -> Self {
        let f = self.f;
        let eq = f.square.get_or_init(|| {
            Equation::new(format!("{}_square", f.prefix), Op::Square, &f.p, f.n)
        });
        let x = self.val();
        let (q, r) = (&x * &x).div_rem(&f.p);
        let row = eq.emit(f.c, |out| {
            for v in [&x, &r, &q] {
                put_nat(out, v, eq.width);
            }
        });
        f.c.copy(self.port, row, eq.width);
        f.from_port(at(row, eq.result), r)
    }
    pub fn twice(self) -> Self {
        self + self
    }
    // The quotient of 2*x by p is the lexicographic sign, provided
    // both x and the remainder are canonical.
    pub fn upper(self) -> Port {
        self.canonical();
        let twice = self.twice();
        twice.canonical();
        at(twice.port, 8 * self.f.n)
    }

    // Compute ac ± bd and ad + bc. Both input sums and all three
    // products stay in Z. For subtraction p² makes the quotient unsigned.
    pub fn pair([a, b]: [Self; 2], [c, d]: [Self; 2], subtract: bool) -> [Self; 2] {
        let f = a.f;
        let sign = if subtract { -1 } else { 1 };
        let eq = f
            .pair
            .get_or_init(|| Equation::new(format!("{}_pair", f.prefix), Op::Pair(sign), &f.p, f.n));
        assert!(eq.op == Op::Pair(sign));
        let inputs = [a, b, c, d];
        let (row, real, cross) = {
            let values = f.values.borrow();
            let [x, y, u, v] = inputs.map(|x| &values[x.index]);
            let (s, t) = (x + y, u + v);
            let (ac, bd) = (x * u, y * v);
            let (q1, cross) = (&s * &t - &ac - &bd).div_rem(&f.p);
            let (q0, real) = if subtract {
                ac + &eq.bias - bd
            } else {
                ac + bd
            }
            .div_rem(&f.p);
            let row = eq.emit(f.c, |out| {
                for value in [x, y, u, v, &real, &cross, &q0, &q1, &s, &t] {
                    put_nat(out, value, eq.width);
                }
            });
            (row, real, cross)
        };
        for (i, x) in inputs.into_iter().enumerate() {
            f.c.copy(x.port, at(row, i * eq.width), eq.width);
        }
        [
            f.from_port(at(row, eq.result), real),
            f.from_port(at(row, eq.result + eq.width), cross),
        ]
    }
    fn op(self, b: Self, op: Op, sub: bool) -> Self {
        let f = self.f;
        let eq = if op == Op::Mul { &f.mul } else { &f.add };
        let (row, result) = {
            let left = f.values.borrow();
            let right = b.f.values.borrow();
            let (x, y) = (&left[self.index], &right[b.index]);
            // Subtraction uses the addition matrix with the result on the left.
            let (q, result) = if sub {
                if x >= y {
                    (Nat::default(), x - y)
                } else {
                    (Nat::from(1u8), x + &f.p - y)
                }
            } else if op == Op::Mul {
                (x * y).div_rem(&f.p)
            } else {
                let mut sum = x + y;
                let q = sum >= f.p;
                if q {
                    sum -= &f.p;
                }
                (Nat::from(u8::from(q)), sum)
            };
            let (a, r) = if sub { (&result, x) } else { (x, &result) };
            let row = eq.emit(f.c, |out| {
                for value in [a, y, r] {
                    put_nat(out, value, eq.width);
                }
                put_nat(out, &q, eq.qbits);
            });
            (row, result)
        };
        let out = at(row, eq.result);
        f.c.copy(self.port, if sub { out } else { row }, 8 * f.n);
        f.c.copy(b.port, at(row, 8 * f.n), 8 * f.n);
        f.from_port(if sub { row } else { out }, result)
    }
}
impl Add for F<'_> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        self.op(b, Op::Add, false)
    }
}
impl Sub for F<'_> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self.op(b, Op::Add, true)
    }
}
impl Mul for F<'_> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        self.op(b, Op::Mul, false)
    }
}
impl Neg for F<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        self.f.k(0) - self
    }
}
