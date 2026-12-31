//! One row per affine operation, with four products in the shared field
//! multiplier. The small linear combinations stay here so the operands,
//! carries and case flags can be shared across the coordinate equations.
use super::*;

// 256-bit little-endian slots. The first eleven are common to both laws.
const AX: usize = 0;
const AY: usize = 1;
const SLOPE: usize = 2;
const DEN: usize = 3;
const NUM: usize = 4;
const XX: usize = 5;
const SS: usize = 6;
const DELTA: usize = 7;
const PRODUCT: usize = 8;
const X: usize = 9;
const Y: usize = 10;
const BX: usize = 11;
const BY: usize = 12;
const DX: usize = 13;
const TANGENT_X: usize = 14;
const TANGENT_Y: usize = 15;
const LIVE_AY: usize = 16;
const LIVE_BY: usize = 17;
const SKIP_AX: usize = 18;
const LEFT_BX: usize = 19;

pub(super) const fn wire(slot: usize) -> u32 {
    2 + 256 * slot as u32
}

// Each linear combination, plus an optional curve coefficient on a
// finite tangent, vanishes modulo p. Use eight radix-2^32 equations with
// a signed four-bit quotient and seven signed four-bit internal carries.
// All sums here have at most five positive and four negative units of
// weight, so the quotient and each carry fit even at the limb extremes.
pub(super) struct Equation(pub(super) &'static [(usize, i8)], pub(super) bool);

const DELTA_EQ: Equation = Equation(&[(AX, 1), (X, -1), (DELTA, -1)], false);
const DOUBLE: [Equation; 4] = [
    Equation(&[(AY, 2), (DEN, -1)], false),
    Equation(&[(XX, 3), (NUM, -1)], true),
    Equation(&[(SS, 1), (AX, -2), (X, -1)], false),
    Equation(&[(PRODUCT, 1), (AY, -1), (Y, -1)], false),
];
// On a chord XX and TANGENT_Y are zero. On a tangent DX and the
// difference of the two live ordinates are zero. In both cases the
// denominator is nonzero and the last two equations give the usual
// x = slope² - ax - bx and y = slope * (ax - x) - ay.
//
// With slope forced to zero the same two equations return
//   O + B   => (bx, by)        via LEFT_BX
//   A + O   => (ax, ay)        via SKIP_AX
//   A + -A  => (ax-bx, ay+by) = O
// including O + O. The masks never multiply signed differences.
const ADD: [Equation; 5] = [
    Equation(&[(BX, 1), (AX, -1), (DX, -1)], false),
    Equation(&[(DX, 1), (TANGENT_Y, 2), (DEN, -1)], false),
    Equation(&[(XX, 3), (LIVE_BY, 1), (LIVE_AY, -1), (NUM, -1)], true),
    Equation(
        &[
            (SS, 1),
            (AX, -1),
            (BX, -1),
            (SKIP_AX, 2),
            (LEFT_BX, 2),
            (X, -1),
        ],
        false,
    ),
    Equation(
        &[
            (PRODUCT, 1),
            (AY, 1),
            (BY, 1),
            (LIVE_AY, -2),
            (LIVE_BY, -1),
            (Y, -1),
        ],
        false,
    ),
];

fn equations(double: bool) -> impl Iterator<Item = &'static Equation> {
    std::iter::once(&DELTA_EQ).chain(if double { &DOUBLE[..] } else { &ADD[..] })
}

impl Equation {
    pub(super) fn constrain(&self, t: &mut TableSpec, start: u32, p: &[u32], tangent: u32) {
        for (i, &word) in p.iter().enumerate() {
            let mut terms = Vec::new();
            for &(slot, coeff) in self.0 {
                let base = wire(slot) + 32 * i as u32;
                terms.extend((0..32).map(|j| (base + j, coeff, j as u8)));
            }
            if self.1 && i == 0 {
                terms.push((tangent, -3, 0));
            }
            // sum_i + carry_i - q*p_i - 2^32 * carry_{i+1} = 0
            // There is no incoming carry at limb 0 or outgoing carry at 7.
            for (j, coeff) in [1, 2, 4, -8].into_iter().enumerate() {
                let q = start + j as u32;
                for bit in 0..32 {
                    if word >> bit & 1 != 0 {
                        terms.push((q, -coeff, bit));
                    }
                }
                let carry = q + 4 * i as u32;
                if i != 0 {
                    terms.push((carry, coeff, 0));
                }
                if i != 7 {
                    terms.push((carry + 4, -coeff, 32));
                }
            }
            t.constraints.push(SparseRow::weighted(terms));
        }
    }

    pub(super) fn hints(&self, slots: &[u8], p: &[u32], tangent: bool) -> u32 {
        let sum = |i: usize| {
            self.0
                .iter()
                .map(|&(slot, coeff)| {
                    let start = 32 * slot + 4 * i;
                    let word = u32::from_le_bytes(slots[start..start + 4].try_into().unwrap());
                    i64::from(word) * i64::from(coeff)
                })
                .sum::<i64>()
                - if self.1 && tangent && i == 0 { 3 } else { 0 }
        };
        // The low four bits determine the quotient since p is odd.
        let q = (-8..8)
            .find(|&q| (sum(0) - q * i64::from(p[0])) & 15 == 0)
            .unwrap();
        let mut out = q as u32 & 15;
        let mut carry = 0;
        for (i, &word) in p.iter().enumerate() {
            let total = sum(i) + carry - q * i64::from(word);
            debug_assert_eq!(total as u32, 0);
            carry = total >> 32;
            debug_assert!((-8..8).contains(&carry));
            if i < 7 {
                out |= (carry as u32 & 15) << (4 * (i + 1));
            }
        }
        debug_assert_eq!(carry, 0);
        out
    }
}

// Bit eight of 255 + popcount(v) is exactly [v != 0].
fn nonzero(t: &mut TableSpec, slot: usize, count: u32) -> u32 {
    let mut terms: Vec<_> = (0..256).map(|i| (wire(slot) + i, 1, 0)).collect();
    terms.extend((0..8).map(|j| (1, 1, j)));
    terms.extend((0..9).map(|j| (count + j, -1, j as u8)));
    t.constraints.push(SparseRow::weighted(terms));
    count + 8
}

fn mask(t: &mut TableSpec, out: usize, bit: u32, invert: bool, input: usize) {
    let factor = if invert {
        vec![(1, 1), (bit, -1)]
    } else {
        vec![(bit, 1)]
    };
    for i in 0..256 {
        t.constraints.push(SparseRow::bilinear_product(
            vec![(wire(out) + i, 1)],
            factor.clone(),
            vec![(wire(input) + i, 1)],
        ));
    }
}

fn matrix(p: &Nat, p256: bool, double: bool) -> TableSpec {
    let start = wire(if double { BX } else { LEFT_BX + 1 });
    let counts = start + 32 * equations(double).count() as u32;
    let mut t = table("", counts - 2 + if double { 18 } else { 38 });
    // Boundary points and ROM entries are canonical. Enforce the same
    // invariant once per result, including points written to the joint table.
    for slot in [X, Y] {
        canonical(&mut t, wire(slot), 256, p);
    }
    let finite = nonzero(&mut t, AY, counts);
    let slope_nz = nonzero(&mut t, SLOPE, counts + 9);
    let (live, tangent) = if double {
        (finite, finite)
    } else {
        canonical(&mut t, wire(DX), 256, p);
        let other = nonzero(&mut t, BY, counts + 18);
        let distinct = nonzero(&mut t, DX, counts + 27);
        // At equal x, finite points have either equal y or opposite
        // parity (p is odd). No finite point has y=0 in these groups.
        let mut d = SsaDag::new();
        let [a, b, diff, ay, by] =
            [finite, other, distinct, wire(AY), wire(BY)].map(|w| d.external(w));
        let both = d.and(a, b);
        let parity = d.xor(ay, by);
        let same = d.not(diff);
        let opposite = d.and(same, parity);
        let usable = d.not(opposite);
        let active = d.and(both, usable);
        let dbl = d.and(active, same);
        let flags = d.lower_into(&mut t, &[active, dbl]);
        let live = counts + 36;
        let tangent = counts + 37;
        linear(&mut t, [(live, 1), (flags[0], -1)]);
        linear(&mut t, [(tangent, 1), (flags[1], -1)]);
        mask(&mut t, TANGENT_X, tangent, false, AX);
        mask(&mut t, TANGENT_Y, tangent, false, AY);
        mask(&mut t, LIVE_AY, live, false, AY);
        mask(&mut t, LIVE_BY, live, false, BY);
        mask(&mut t, SKIP_AX, live, true, AX);
        mask(&mut t, LEFT_BX, finite, true, BX);
        (live, tangent)
    };
    // For identities and verticals the affine slope is forced to zero.
    // This masks both slope products without copying the candidate point.
    t.constraints
        .push(SparseRow::product(vec![(slope_nz, 1)], live, slope_nz));
    let modulus = p.to_u32_digits();
    for (i, eq) in equations(double).enumerate() {
        eq.constrain(
            &mut t,
            start + 32 * i as u32,
            &modulus,
            if p256 { tangent } else { 0 },
        );
    }
    t
}

// Each step needs the same two squares and two general products. Their
// operands are already fixed by ports, so we can emit the product rows
// in runs of equal stride without delaying the following group operation.
#[must_use]
struct Products<'a> {
    row: Port,
    x: F<'a>,
    slope: F<'a>,
    den: F<'a>,
    delta: F<'a>,
}

impl Products<'_> {
    fn bind(self) {
        let bind = |v: F<'_>, slot| v.f.c.copy(v.port, at(self.row, 256 * slot), 256);
        bind(self.x.symmetric_square(), XX);
        bind(self.slope * self.den, NUM);
        bind(self.slope.symmetric_square(), SS);
        bind(self.slope * self.delta, PRODUCT);
    }
}

impl Curve<'_> {
    pub(super) fn double<'a>(&'a self, a: Point<'a>) -> Point<'a> {
        let (out, products) = self.step(a, None);
        products.bind();
        out
    }

    pub(super) fn add<'a>(&'a self, a: Point<'a>, b: Point<'a>) -> Point<'a> {
        let (out, products) = self.step(a, Some(b));
        products.bind();
        out
    }

    pub(super) fn radix4<'a>(
        &'a self,
        mut digits: impl ExactSizeIterator<Item = Point<'a>>,
    ) -> Point<'a> {
        let mut acc = digits.next().unwrap();
        let mut additions = Vec::with_capacity(digits.len());
        for point in digits {
            let (next, products) = self.step(self.double(self.double(acc)), Some(point));
            additions.push(products);
            acc = next;
        }
        for products in additions {
            products.bind();
        }
        acc
    }

    fn step<'a>(&'a self, a: Point<'a>, other: Option<Point<'a>>) -> (Point<'a>, Products<'a>) {
        let f = &self.base;
        let p = &f.p;
        let double = other.is_none();
        let b = other.unwrap_or(a);
        let (ax, ay, bx, by) = (a.x.val(), a.y.val(), b.x.val(), b.y.val());
        let zero = Nat::default();
        let dx = if double {
            Nat::default()
        } else {
            (&bx + p - &ax) % p
        };
        let left = ay == zero;
        let right = by == zero;
        let live = if double {
            !left
        } else {
            !left && !right && (dx != zero || ay == by)
        };
        let tangent = live && dx == zero;
        let den = if tangent {
            (&ay << 1usize) % p
        } else {
            dx.clone()
        };
        let xx = if tangent {
            &ax * &ax % p
        } else {
            Nat::default()
        };
        let num = if tangent {
            (&xx * 3u8 + p - if self.p256 { 3u8 } else { 0 }) % p
        } else if live {
            (&by + p - &ay) % p
        } else {
            Nat::default()
        };
        let slope = &num * den.modinv(p).unwrap_or_default() % p;
        let ss = &slope * &slope % p;
        let (x, y) = if live {
            let x = (&ss + p + p - &ax - &bx) % p;
            let y = (&slope * (&ax + p - &x) + p - &ay) % p;
            (x, y)
        } else if left {
            (bx.clone(), by.clone())
        } else if right {
            (ax.clone(), ay.clone())
        } else {
            (Nat::default(), Nat::default())
        };
        let delta = (&ax + p - &x) % p;
        let product = &slope * &delta % p;
        let mut data = Vec::with_capacity(672);
        let mut put = |v: &Nat| {
            let start = data.len();
            data.extend(v.to_bytes_le());
            data.resize(start + 32, 0);
        };
        for v in [
            &ax, &ay, &slope, &den, &num, &xx, &ss, &delta, &product, &x, &y,
        ] {
            put(v);
        }
        if !double {
            for v in [&bx, &by, &dx] {
                put(v);
            }
            for (take, value) in [
                (tangent, &ax),
                (tangent, &ay),
                (live, &ay),
                (live, &by),
                (!live, &ax),
                (left, &bx),
            ] {
                put(if take { value } else { &zero });
            }
        }
        let modulus = p.to_u32_digits();
        for eq in equations(double) {
            let hints = eq.hints(&data, &modulus, tangent && self.p256);
            data.extend(hints.to_le_bytes());
        }
        let count = |x: &Nat| x.count_ones() + 255;
        let mut bits = count(&ay) | (count(&slope) << 9);
        if !double {
            bits |= (count(&by) << 18)
                | (count(&dx) << 27)
                | (u64::from(live) << 36)
                | (u64::from(tangent) << 37);
        }
        data.extend_from_slice(&bits.to_le_bytes()[..if double { 3 } else { 5 }]);
        let name = if double {
            "ecdsa_dbl_ctrl"
        } else {
            "ecdsa_add_ctrl"
        };
        let row = f.c.row(name, || matrix(p, self.p256, double), &data);
        let port = |slot: usize| at(row, 256 * slot);
        let bind = |v: F<'a>, slot| f.c.copy(v.port, port(slot), 256);
        bind(a.x, AX);
        bind(a.y, AY);
        if !double {
            bind(b.x, BX);
            bind(b.y, BY);
        }
        let out = Point {
            x: f.from_port(port(X), x),
            y: f.from_port(port(Y), y),
        };
        let products = Products {
            row,
            x: if double {
                f.from_port(port(AX), ax)
            } else {
                f.from_port(port(TANGENT_X), if tangent { ax } else { zero })
            },
            slope: f.from_port(port(SLOPE), slope),
            den: f.from_port(port(DEN), den),
            delta: f.from_port(port(DELTA), delta),
        };
        (out, products)
    }
}
