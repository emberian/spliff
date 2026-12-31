//! Affine Straus verification over both prime-order curves. No selector,
//! table address, denominator or scalar split is trusted to the host.
use super::*;
use k256::elliptic_curve::{bigint::Encoding, Curve as _, Group};
use num_integer::Integer;

pub(super) struct Curve<'c> {
    base: Field<'c>,
    pub scalar: Field<'c>,
    p256: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Point<'a> {
    pub x: F<'a>,
    pub y: F<'a>,
}

#[derive(Clone, Copy)]
struct Bit(Port, bool);

impl Bit {
    fn select<'a>(self, yes: F<'a>, no: F<'a>) -> F<'a> {
        let f = yes.f;
        let selected = if self.1 { yes } else { no };
        let mut data = [0; 97];
        data[..32].copy_from_slice(&yes.bytes());
        data[32..64].copy_from_slice(&no.bytes());
        data[64..96].copy_from_slice(&selected.bytes());
        data[96] = u8::from(self.1);
        let row = f.c.row(
            "ecdsa_mux",
            || {
                let mut t = table("", 769);
                for i in 2..258 {
                    // out - no = bit * (yes - no).
                    let dst = t.num_wires;
                    t.num_wires += 1;
                    t.forward_schedule
                        .push(spliff_core::BitSliceOp::And { dst, a: 770, b: i });
                    t.constraints
                        .push(SparseRow::product(vec![(dst, 1)], 770, i));
                    t.constraints.push(SparseRow::product(
                        vec![(dst, 1), (i + 256, 1), (i + 512, -1)],
                        770,
                        i + 256,
                    ));
                }
                t
            },
            &data,
        );
        f.c.copy(yes.port, row, 256);
        f.c.copy(no.port, at(row, 256), 256);
        f.c.copy(self.0, at(row, 768), 1);
        f.from_port(at(row, 512), selected.val())
    }

    fn point<'a>(self, yes: Point<'a>, no: Point<'a>) -> Point<'a> {
        Point {
            x: self.select(yes.x, no.x),
            y: self.select(yes.y, no.y),
        }
    }
}

// The only internal encoding of infinity is (0,0). Neither prime-order
// group has a finite point of order two, so y=0 identifies infinity.
// Compare canonical coordinates, never redundant modular residues.
fn cases(a: Point<'_>, b: Point<'_>) -> [Bit; 5] {
    let c = a.x.f.c;
    let coords = [a.x, a.y, b.x, b.y];
    let mut data = [0u8; 129];
    for (dst, x) in data.chunks_exact_mut(32).zip(coords) {
        dst.copy_from_slice(&x.bytes());
    }
    let left = a.y.val() == Nat::default();
    let right = b.y.val() == Nat::default();
    let vertical = a.x.val() == b.x.val();
    let opposite = vertical && a.y.val() != b.y.val();
    let flags = [left, right, vertical, opposite, left || right || opposite];
    for (i, bit) in flags.iter().enumerate() {
        data[128] |= u8::from(*bit) << i;
    }
    let row = c.row(
        "ecdsa_cases",
        || {
            let mut t = table("", 1029);
            for base in [2, 258, 514, 770] {
                canonical(&mut t, base, 256, &a.x.f.p);
            }
            let mut d = SsaDag::new();
            let mut equal = |x: u32, y: u32| {
                let different = (0..256).fold(SsaBit::ZERO, |sum, i| {
                    let a = d.external(x + i);
                    let b = if y == 0 {
                        SsaBit::ZERO
                    } else {
                        d.external(y + i)
                    };
                    let diff = d.xor(a, b);
                    d.or(sum, diff)
                });
                d.not(different)
            };
            let (l, r, v, eq) = (equal(258, 0), equal(770, 0), equal(2, 514), equal(258, 770));
            let diff = d.not(eq);
            let opp = d.and(v, diff);
            let identity = d.or(l, r);
            let skip = d.or(identity, opp);
            for (i, w) in d
                .lower_into(&mut t, &[l, r, v, opp, skip])
                .into_iter()
                .enumerate()
            {
                linear(&mut t, [(1026 + i as u32, 1), (w, -1)]);
            }
            t
        },
        &data,
    );
    for (i, coord) in coords.iter().enumerate() {
        c.copy(coord.port, at(row, 256 * i), 256);
    }
    std::array::from_fn(|i| Bit(at(row, 1024 + i), flags[i]))
}

// Continued fractions give e = (+/- d) * u mod n. Stop at the first
// remainder below 2^128. The previous remainder times d is at most n,
// so d also fits in 128 bits. Only the identities below enter the proof.
fn short_ratio(n: &Nat, u: Nat) -> (Nat, Nat, bool) {
    let (mut prev, mut rem) = (n.clone(), u);
    let (mut old, mut d) = (Nat::default(), Nat::from(1u8));
    let mut negative = false;
    while rem.bits() > 128 {
        let (k, next) = prev.div_rem(&rem);
        (prev, rem) = (rem, next);
        (old, d) = (d.clone(), old + k * d);
        negative = !negative;
    }
    (d, rem, negative)
}

impl<'c> Curve<'c> {
    pub fn new(c: &'c Circuit, p256: bool) -> Self {
        let pow = |i: usize| Nat::from(1u8) << i;
        let (p, n) = if p256 {
            (
                pow(256) - pow(224) + pow(192) + pow(96) - 1u8,
                p256::NistP256::ORDER,
            )
        } else {
            (pow(256) - pow(32) - 977u32, k256::Secp256k1::ORDER)
        };
        Self {
            base: Field::new(c, "ecdsa_fp", p, 32),
            scalar: Field::new(c, "ecdsa_fn", Nat::from_bytes_be(&n.to_be_bytes()), 32),
            p256,
        }
    }

    pub fn reduce(&self, x: &Nat) -> (Port, F<'_>) {
        let mut wide = [0; 64];
        let bytes = x.to_bytes_le();
        wide[..bytes.len()].copy_from_slice(&bytes);
        let (port, r) = self.scalar.reduce(&wide);
        self.scalar.c.pin(at(port, 256), &[0; 32]);
        (port, r)
    }

    pub fn point(&self, xy: &[u8; 64]) -> Point<'_> {
        let f = &self.base;
        let x = f.var(Nat::from_bytes_be(&xy[..32]));
        let y = f.var(Nat::from_bytes_be(&xy[32..]));
        let b = if self.p256 {
            f.constant(
                Nat::parse_bytes(
                    b"5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b",
                    16,
                )
                .unwrap(),
            )
        } else {
            f.k(7)
        };
        let xx = x.sq();
        let rhs = if self.p256 { xx - f.k(3) } else { xx };
        y.sq().eq(rhs * x + b);
        Point { x, y }
    }

    fn identity(&self) -> Point<'_> {
        Point {
            x: self.base.k(0),
            y: self.base.k(0),
        }
    }

    fn generators(&self) -> [Point<'_>; 2] {
        // Fixed G and [2^128]G. All coordinates are pinned in the key.
        let pair = if self.p256 {
            let g = p256::ProjectivePoint::GENERATOR;
            [g, (0..128).fold(g, |p, _| p.double())].map(|p| p.to_encoded_point(false))
        } else {
            let g = k256::ProjectivePoint::GENERATOR;
            [g, (0..128).fold(g, |p, _| p.double())].map(|p| p.to_encoded_point(false))
        };
        pair.map(|p| Point {
            x: self.base.constant(Nat::from_bytes_be(p.x().unwrap())),
            y: self.base.constant(Nat::from_bytes_be(p.y().unwrap())),
        })
    }

    fn add<'a>(&'a self, a: Point<'a>, b: Point<'a>, doubling: bool) -> Point<'a> {
        let f = &self.base;
        let [left, right, same_x, opposite, skip] = cases(a, b);
        let xx = a.x.sq();
        let tangent = xx.twice() + xx;
        let tangent = if self.p256 { tangent - f.k(3) } else { tangent };
        let (den, num) = if doubling {
            (a.y.twice(), tangent)
        } else {
            (
                same_x.select(a.y.twice(), b.x - a.x),
                same_x.select(tangent, b.y - a.y),
            )
        };
        // In every live case den != 0: distinct x for a chord, 2y != 0
        // for a finite tangent. The other cases discard the affine result.
        let num = skip.select(f.k(0), num);
        let slope = f.var(num.val() * den.val().modinv(&f.p).unwrap_or_default() % &f.p);
        (slope * den).eq(num);
        let x = slope.sq() - a.x - b.x;
        let y = slope * (a.x - x) - a.y;
        let candidate = Point { x, y };
        if doubling {
            return left.point(self.identity(), candidate);
        }
        let sum = opposite.point(self.identity(), candidate);
        left.point(b, right.point(a, sum))
    }

    pub fn verify<'a>(&'a self, q: Point<'a>, nonce: Point<'a>, [r, s]: [F<'a>; 2], z: F<'a>) {
        let f = &self.scalar;
        let inv = s.val().modinv(&f.p).unwrap_or_default();
        let (d, e, negative) = short_ratio(&f.p, r.val() * &inv % &f.p);
        let (d, e) = (f.var(d), f.var(e));
        for x in [d, e] {
            f.c.pin(at(x.port, 128), &[0; 16]);
        }
        d.inv();
        // Only bit zero is consumed, by both the scalar and point muxes.
        let neg = Bit(f.var(Nat::from(u8::from(negative))).port, negative);
        let signed = neg.select(-d, d);
        let t = f.var(signed.val() * z.val() * inv % &f.p);
        (signed * r).eq(e * s);
        (signed * z).eq(t * s);

        // Check e Q + t G - signed R = O. Since signed and s are units
        // in Fn this is equivalent to s R = z G + r Q. Split t at 128
        // and interleave four binary streams in one 16-entry Straus table.
        let minus_r = Point {
            x: nonce.x,
            y: neg.select(nonce.y, -nonce.y),
        };
        let [g, h] = self.generators();
        let mut entries = [self.identity(); 16];
        for (bit, base) in [minus_r, q, g, h].into_iter().enumerate() {
            let half = 1 << bit;
            entries[half] = base;
            for j in 1..half {
                entries[half + j] = self.add(entries[j], base, false);
            }
        }
        let mut acc = self.identity();
        for i in (0..128).rev() {
            let mut points = entries;
            for (k, (x, j)) in [(d, i), (e, i), (t, i), (t, i + 128)]
                .into_iter()
                .enumerate()
            {
                let select = Bit(at(x.port, j), x.val().bit(j as u64));
                for l in 0..(8 >> k) {
                    points[l] = select.point(points[2 * l + 1], points[2 * l]);
                }
            }
            acc = if i == 127 {
                points[0]
            } else {
                self.add(self.add(acc, acc, true), points[0], false)
            };
        }
        acc.x.eq(self.base.k(0));
        acc.y.eq(self.base.k(0));
    }
}

#[test]
fn passkey_exceptional_additions() -> Result<()> {
    let (_, opening) = passkey::demo_row(0)?;
    let mut w = witness("passkey/add", 1)?;
    let c = Circuit::new(&w);
    let curve = Curve::new(&c, true);
    let q = curve.point(&opening.public_key);
    let origin = curve.identity();
    let neg = Point { x: q.x, y: -q.y };
    let mut bytes = [4u8; 65];
    bytes[1..].copy_from_slice(&opening.public_key);
    let key = p256::PublicKey::from_sec1_bytes(&bytes).unwrap();
    let two = key.to_projective().double().to_encoded_point(false);
    let twice = curve.point(two.as_bytes()[1..].try_into()?);
    for (a, b, want) in [
        (q, q, twice),
        (q, neg, origin),
        (q, origin, q),
        (origin, q, q),
        (origin, origin, origin),
    ] {
        let sum = curve.add(a, b, false);
        sum.x.eq(want.x);
        sum.y.eq(want.y);
    }
    c.finish(&mut w)?;
    let id = w
        .srel
        .tables
        .iter()
        .position(|t| t.name == "ecdsa_cases")
        .unwrap();
    for i in 0..5 {
        let mut row = crate::tests::check_row(&w, id, i);
        for selector in 1026..1031 {
            row[selector] ^= true;
            assert!(!w.srel.tables[id].check_assignment(&row));
            row[selector] ^= true;
        }
    }
    Ok(())
}
