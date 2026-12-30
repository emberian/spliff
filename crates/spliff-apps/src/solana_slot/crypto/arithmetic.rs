//! Integer equations for a*b = q*p + r, a+b = q*p + r and
//! digest = q*p + r. Multiplication uses exact unsigned product links.
//! Intermediate residues may be redundant. Canonical encodings are
//! enforced at every boundary that observes bits or compares values.
use super::*;

mod products;
use products::Products;

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Add,
    Mul,
    Reduce,
}

fn limbs(bytes: &[u8]) -> Vec<i64> {
    bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]) as i64)
        .collect()
}
struct Equation {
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
    fn new(op: Op, modulus: &Nat, bytes: usize) -> Self {
        let p = limbs(&le(modulus, bytes));
        let n = p.len();
        let (input, quotient, columns, carry) = match op {
            Op::Mul => (2 * n, n, 2 * n, 24),
            Op::Reduce => (32, 33 - n, 33, 24),
            Op::Add => (2 * n, 1, n + 1, 8),
        };
        Self {
            op,
            p,
            input,
            quotient,
            columns,
            carry,
            products: if op == Op::Mul {
                Products::new(bytes)
            } else {
                Products::default()
            },
        }
    }
    fn hints(&self) -> usize {
        16 * (self.input + self.quotient + self.p.len())
            + self.products.bits
            + (self.columns - 1) * self.carry
    }
    fn data(&self, mut src: Vec<u8>, q: &Nat, r: &Nat) -> Result<Vec<u8>> {
        let n = self.p.len();
        let x = limbs(&src);
        let quotient = le(q, 2 * self.quotient);
        let residue = le(r, 2 * n);
        src.extend(&quotient);
        src.extend(&residue);
        let q = limbs(&quotient);
        let r = limbs(&residue);
        let mut words = vec![0u64; self.hints().div_ceil(64)];
        let mut hints = Row {
            data: &mut words,
            pos: 0,
        };
        hints.bytes(&src);
        let mut columns = vec![0; self.columns];
        if self.op == Op::Mul {
            self.products.write(&src[..4 * n], &mut columns, &mut hints);
            hints.pos = src.len() * 8 + self.products.bits;
        }
        let mut c = 0i64;
        for (k, column) in columns.into_iter().enumerate() {
            c += column;
            if k < n {
                c -= r[k];
            }
            if self.op == Op::Reduce && k < x.len() {
                c += x[k];
            }
            if self.op == Op::Add && k < n {
                c += x[k] + x[k + n];
            }
            for i in 0..=k.min(n - 1) {
                let j = k - i;
                if j < q.len() {
                    c -= self.p[i] * q[j];
                }
            }
            if c & 65535 != 0 {
                return Err("arithmetic column residue not divisible by 2^16".into());
            }
            c >>= 16;
            if k + 1 < self.columns {
                if c.abs() >= 1 << (self.carry - 1) {
                    return Err("arithmetic carry out of range".into());
                }
                hints.put(c as u64 & ((1 << self.carry) - 1), self.carry);
            }
        }
        if c != 0 {
            return Err("arithmetic final carry nonzero".into());
        }
        if hints.pos != self.hints() {
            return Err("arithmetic hint bit count mismatch".into());
        }
        Ok(words
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .take(self.hints().div_ceil(8))
            .collect())
    }
    fn matrix(&self) -> TableSpec {
        let n = self.p.len();
        let q = 2 + self.input * 16;
        let r = q + self.quotient * 16;
        let carries = r + n * 16 + self.products.bits;
        let mut t = table("", self.hints() as u32);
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
    prefix: &'static str,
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
            prefix,
            n,
            add: Equation::new(Op::Add, &p, n),
            mul: Equation::new(Op::Mul, &p, n),
            reduce: Equation::new(Op::Reduce, &p, n),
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
            &format!("{}_canonical", self.prefix),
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
        let r = &x % &self.p;
        let data = self
            .reduce
            .data(bytes.to_vec(), &(&x / &self.p), &r)
            .unwrap_or_else(|_| {
                self.c.inconsistent.set(true);
                vec![0; self.reduce.hints().div_ceil(8)]
            });
        let row = self
            .c
            .row(&format!("{}_reduce", self.prefix), || self.reduce.matrix(), &data);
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
        le(&self.val(), self.f.n)
    }
    pub fn eq(self, b: Self) {
        // Also fail capture early on an unsatisfied equality. The edge
        // is emitted unconditionally and checked by the link argument.
        if self.val() != b.val() {
            self.f.c.inconsistent.set(true);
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
        let (eq, name) = if op == Op::Mul {
            (&f.mul, "mul")
        } else {
            (&f.add, "add")
        };
        let b_port = b.port;
        let (mut a, b) = (self.val(), b.val());
        let mut r = if sub {
            (&a + &f.p - &b) % &f.p
        } else if op == Op::Mul {
            (&a * &b) % &f.p
        } else {
            (&a + &b) % &f.p
        };
        let result = r.clone();
        if sub {
            std::mem::swap(&mut a, &mut r);
        }
        let q = if op == Op::Mul {
            (&a * &b) / &f.p
        } else {
            (&a + &b) / &f.p
        };
        let data = eq
            .data([le(&a, f.n), le(&b, f.n)].concat(), &q, &r)
            .unwrap_or_else(|_| {
                f.c.inconsistent.set(true);
                vec![0; eq.hints().div_ceil(8)]
            });
        let row =
            f.c.row(&format!("{}_{name}", f.prefix), || eq.matrix(), &data);
        // A Product binding covers every physical row of this table.
        if op == Op::Mul && row.1 == 0 {
            eq.products.links(row.0, &mut f.c.edges.borrow_mut());
        }
        let out = at(row, 16 * (f.n + eq.quotient));
        f.c.copy(self.port, if sub { out } else { row }, 8 * f.n);
        f.c.copy(b_port, at(row, 8 * f.n), 8 * f.n);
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
