//! Integer equations for a*b = q*p + r, a+b = q*p + r and
//! digest = q*p + r. Multiplication uses exact unsigned product links.
//! Intermediate residues may be redundant. Canonical encodings are
//! enforced at every boundary that observes bits or compares values.
use super::*;
use num_integer::Integer;

mod products;
use products::Products;

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Add,
    Mul,
    Reduce,
}

fn write_le(out: &mut [u8], x: &Nat) {
    assert!(x.bits() <= (out.len() * 8) as u64);
    let mut digits = x.iter_u32_digits();
    for chunk in out.chunks_mut(4) {
        let word = digits.next().unwrap_or(0).to_le_bytes();
        chunk.copy_from_slice(&word[..chunk.len()]);
    }
}

// Reuse the digit, carry and product storage for successive physical rows.
struct Scratch {
    bytes: Vec<u8>,
    words: Vec<u64>,
    columns: Vec<i64>,
    values: Vec<[u64; 2]>,
}
struct Equation {
    name: String,
    hints: usize,
    scratch: RefCell<Scratch>,
    op: Op,
    p: Vec<i64>,
    // Number of radix-65536 digits in the unreduced input and quotient.
    input: usize,
    quotient: usize,
    columns: usize,
    carry: usize,
    products: Products,
}
impl Equation {
    fn new(name: String, op: Op, modulus: &Nat, bytes: usize) -> Self {
        let p: Vec<_> = le(modulus, bytes)
            .chunks_exact(2)
            .map(|p| i64::from(u16::from_le_bytes([p[0], p[1]])))
            .collect();
        let n = p.len();
        let (input, quotient, columns, carry) = match op {
            Op::Mul => (2 * n, n, 2 * n, 24),
            Op::Reduce => (32, 33 - n, 33, 24),
            Op::Add => (2 * n, 1, n + 1, 8),
        };
        let products = if op == Op::Mul {
            Products::new(bytes)
        } else {
            Products::default()
        };
        let hints = 16 * (input + quotient + n) + products.bits + (columns - 1) * carry;
        Self {
            name,
            scratch: RefCell::new(Scratch {
                bytes: vec![0; hints.div_ceil(8)],
                words: vec![0; hints.div_ceil(64)],
                columns: vec![0; columns],
                values: Vec::new(),
            }),
            op,
            p,
            input,
            quotient,
            columns,
            carry,
            products,
            hints,
        }
    }
    fn emit(&self, c: &Circuit, input: impl FnOnce(&mut [u8]), q: &Nat, r: &Nat) -> Port {
        let mut scratch = self.scratch.borrow_mut();
        let Scratch { bytes, words, columns, values } = &mut *scratch;
        let len = 2 * (self.input + self.quotient + self.p.len());
        let src = &mut bytes[..len];
        let (x, qr) = src.split_at_mut(2 * self.input);
        let (quotient, residue) = qr.split_at_mut(2 * self.quotient);
        input(x);
        write_le(quotient, q);
        write_le(residue, r);
        words.fill(0);
        columns.fill(0);
        let mut hints = Row { data: words, pos: 0 };
        if let Err(message) = self.write(src, columns, &mut hints, values) {
            c.fail(message);
        }
        for (chunk, word) in bytes.chunks_mut(8).zip(words.iter()) {
            chunk.copy_from_slice(&word.to_le_bytes()[..chunk.len()]);
        }
        c.row(&self.name, || self.matrix(), bytes)
    }
    fn write(
        &self,
        src: &[u8],
        columns: &mut [i64],
        hints: &mut Row<'_>,
        values: &mut Vec<[u64; 2]>,
    ) -> std::result::Result<(), &'static str> {
        let n = self.p.len();
        let limbs = src.as_chunks::<2>().0;
        let digit = |i: usize| i64::from(u16::from_le_bytes(limbs[i]));
        hints.bytes(src);
        if self.op == Op::Mul {
            self.products.write(&src[..4 * n], columns, hints, values);
            hints.pos = src.len() * 8 + self.products.bits;
        }
        let mut c = 0i64;
        for (k, &column) in columns.iter().enumerate() {
            c += column;
            if k < n {
                c -= digit(self.input + self.quotient + k);
            }
            if self.op == Op::Reduce && k < self.input {
                c += digit(k);
            }
            if self.op == Op::Add && k < n {
                c += digit(k) + digit(k + n);
            }
            for i in (k + 1).saturating_sub(self.quotient)..=k.min(n - 1) {
                c -= self.p[i] * digit(self.input + k - i);
            }
            if c & 65535 != 0 {
                return Err("arithmetic column residue not divisible by 2^16");
            }
            c >>= 16;
            if k + 1 < self.columns {
                if c.abs() >= 1 << (self.carry - 1) {
                    return Err("arithmetic carry out of range");
                }
                hints.put(c as u64 & ((1 << self.carry) - 1), self.carry);
            }
        }
        if c != 0 {
            return Err("arithmetic final carry nonzero");
        }
        if hints.pos != self.hints {
            return Err("arithmetic hint bit count mismatch");
        }
        Ok(())
    }
    fn matrix(&self) -> TableSpec {
        let n = self.p.len();
        let q = 2 + self.input * 16;
        let r = q + self.quotient * 16;
        let carries = r + n * 16 + self.products.bits;
        let mut t = table("", self.hints as u32);
        let mut columns = vec![vec![]; self.columns];
        self.products.constrain(&mut t, &mut columns);
        // At most 24 modulus products and 108 * 8 signed 16-bit pieces
        // per column keep |carry| below 24*2^16 + 1024. The last column
        // has no outgoing wire, so telescoping gives equality in Z.
        for (k, mut terms) in columns.into_iter().enumerate() {
            let mut digit = |base: usize, coeff| {
                terms.extend((0..16).map(|j| ((base + j) as u32, coeff, j as u8)));
            };
            if k < n {
                digit(r + 16 * k, -1);
            }
            if self.op == Op::Reduce && k < self.input {
                digit(2 + 16 * k, 1);
            }
            if self.op == Op::Add && k < n {
                digit(2 + 16 * k, 1);
                digit(2 + 16 * (n + k), 1);
            }
            for i in 0..=k.min(n - 1) {
                let j = k - i;
                if j < self.quotient {
                    // Constant modulus digits use three six-bit slices.
                    for a in 0..16 {
                        for b in [0, 6, 12] {
                            let v = ((self.p[i] >> b) & 63) as i8;
                            if v != 0 {
                                terms.push(((q + 16 * j + a) as u32, -v, (a + b) as u8));
                            }
                        }
                    }
                }
            }
            for (idx, shift, sign) in [(k, 16, -1i8), (k.wrapping_sub(1), 0, 1)] {
                if idx >= self.columns - 1 {
                    continue;
                }
                for j in 0..self.carry {
                    let s = j + shift;
                    let weight = if j + 1 == self.carry { -sign } else { sign };
                    terms.push(((carries + idx * self.carry + j) as u32, weight, s as u8));
                }
            }
            t.constraints.push(SparseRow::weighted(terms));
        }
        t
    }
}

pub(super) struct Field<'a> {
    pub c: &'a Circuit,
    pub p: Nat,
    pub n: usize,
    canonical: String,
    values: RefCell<Vec<Nat>>,
    constants: RefCell<HashMap<Nat, (Port, usize)>>,
    add: Equation,
    mul: Equation,
    reduce: Equation,
}
#[derive(Clone, Copy)]
pub(super) struct F<'a> {
    pub f: &'a Field<'a>,
    pub port: Port,
    index: usize,
}
impl<'a> Field<'a> {
    pub fn new(c: &'a Circuit, prefix: &'static str, p: Nat, n: usize) -> Self {
        Self {
            c,
            canonical: format!("{prefix}_canonical"),
            n,
            add: Equation::new(format!("{prefix}_add"), Op::Add, &p, n),
            mul: Equation::new(format!("{prefix}_mul"), Op::Mul, &p, n),
            reduce: Equation::new(format!("{prefix}_reduce"), Op::Reduce, &p, n),
            p,
            values: RefCell::default(),
            constants: RefCell::default(),
        }
    }
    pub fn from_port(&self, port: Port, x: Nat) -> F<'_> {
        let mut values = self.values.borrow_mut();
        let index = values.len();
        values.push(x);
        F {
            f: self,
            index,
            port,
        }
    }
    pub fn var(&self, x: Nat) -> F<'_> {
        let port = self.c.row(
            &self.canonical,
            || {
                // x < p iff x + (2^width - p) does not carry out.
                let bound = (Nat::from(1u8) << (8 * self.n)) - &self.p;
                let mut t = table("", (8 * self.n) as u32);
                let mut carry = 0;
                for j in 0..8 * self.n {
                    carry = full(&mut t, 2 + j as u32, bound.bit(j as u64) as u32, carry).1;
                }
                linear(&mut t, [(carry, 1)]);
                t
            },
            &le(&x, self.n),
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
        let row = self
            .reduce
            .emit(self.c, |out| out.copy_from_slice(bytes), &q, &r);
        let out = self.var(r);
        self.c.copy(
            at(row, 512 + 16 * self.reduce.quotient),
            out.port,
            8 * self.n,
        );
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
    pub fn twice(self) -> Self {
        self + self
    }
    // The quotient of 2*x by p is the lexicographic sign, provided
    // both x and the remainder are canonical.
    pub fn upper(self) -> Port {
        self.canonical();
        let twice = self.twice();
        twice.canonical();
        // Add uses a full digit for q. Its upper 15 bits must vanish.
        let q = Port(twice.port.0, twice.port.1, 2 + 16 * self.f.n as u32);
        self.f
            .c
            .edges
            .borrow_mut()
            .push(WireLink::Pin(at(q, 1), 15, 0));
        q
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
                (x + y).div_rem(&f.p)
            };
            let (a, r) = if sub { (&result, x) } else { (x, &result) };
            let row = eq.emit(
                f.c,
                |buf| {
                    write_le(&mut buf[..f.n], a);
                    write_le(&mut buf[f.n..], y);
                },
                &q,
                r,
            );
            (row, result)
        };
        // A Product binding covers every physical row of this table.
        if op == Op::Mul && row.1 == 0 {
            eq.products.links(row.0, &mut f.c.edges.borrow_mut());
        }
        let out = at(row, 16 * (f.n + eq.quotient));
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
