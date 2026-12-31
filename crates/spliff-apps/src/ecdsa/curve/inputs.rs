//! The scalar checks, curve equations and sign choice occur once per
//! signature. Sharing their row avoids a separate folded panel per check.
use super::affine::{wire, Equation};
use super::*;

const R: usize = 0;
const S: usize = 1;
const QX: usize = 2;
const QY: usize = 3;
const RX: usize = 4;
const RY: usize = 5;
const Q_X_CUBE: usize = 6;
const Q_Y_SQUARE: usize = 7;
const R_X_CUBE: usize = 8;
const R_Y_SQUARE: usize = 9;
const B: usize = 10;
const D: usize = 11;
const MASK_D: usize = 12;
const MASK_Y: usize = 13;
const SIGNED: usize = 14;
const MINUS_Y: usize = 15;
const CARRIES: u32 = wire(16);
const NEGATIVE: u32 = CARRIES + 4 * 32;
const INPUT_BITS: u32 = NEGATIVE - 1; // Exclude wires 0 and 1, include the sign.

fn equations(p256: bool) -> [Equation; 4] {
    [
        // signed = (-1)^negative d mod n, minus_y = -(-1)^negative R.y mod p.
        Equation(&[(D, 1), (MASK_D, -2), (SIGNED, -1)], false),
        Equation(&[(MASK_Y, 2), (RY, -1), (MINUS_Y, -1)], false),
        Equation(
            if p256 {
                &[(Q_X_CUBE, 1), (QX, -3), (B, 1), (Q_Y_SQUARE, -1)]
            } else {
                &[(Q_X_CUBE, 1), (B, 1), (Q_Y_SQUARE, -1)]
            },
            false,
        ),
        Equation(
            if p256 {
                &[(R_X_CUBE, 1), (RX, -3), (B, 1), (R_Y_SQUARE, -1)]
            } else {
                &[(R_X_CUBE, 1), (B, 1), (R_Y_SQUARE, -1)]
            },
            false,
        ),
    ]
}

pub(super) struct Inputs<'a> {
    pub q: Point<'a>,
    pub nonce: Point<'a>,
    pub r: F<'a>,
    pub s: F<'a>,
    pub d: F<'a>,
    pub e: F<'a>,
    pub signed: F<'a>,
    pub minus_y: F<'a>,
    pub inv: Nat,
}

impl Curve<'_> {
    pub(super) fn inputs(
        &self,
        key: &[u8; 64],
        nonce: Option<&[u8; 64]>,
        sig: &[u8; 64],
    ) -> Inputs<'_> {
        let f = &self.base;
        let (p, n) = (&f.p, &self.scalar.p);
        let b = if self.p256 {
            Nat::parse_bytes(
                b"5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b",
                16,
            )
            .unwrap()
        } else {
            Nat::from(7u8)
        };
        let [r, s] = split(sig);
        let inv = s.modinv(n).unwrap_or_default();
        let (d, e, negative) = short_ratio(n, &r * &inv % n);
        let [qx, qy] = split(key);
        let [rx, ry] = split(nonce.unwrap_or(&[0; 64]));
        let signed = if negative { n - &d } else { d.clone() };
        let minus_y = if negative { ry.clone() } else { (p - &ry) % p };
        let words = [n.to_u32_digits(), p.to_u32_digits()];
        let modulus = |i: usize| &words[usize::from(i != 0)];
        let mut data = [0; INPUT_BITS.div_ceil(8) as usize];
        let mut put = |slot, x: &Nat| {
            let bytes = x.to_bytes_le();
            let start = 32 * slot;
            data[start..start + bytes.len()].copy_from_slice(&bytes);
        };
        put(R, &r);
        put(S, &s);
        put(B, &b);
        if nonce.is_some() {
            for (slot, x) in [
                (QX, &qx),
                (QY, &qy),
                (RX, &rx),
                (RY, &ry),
                (D, &d),
                (SIGNED, &signed),
                (MINUS_Y, &minus_y),
            ] {
                put(slot, x);
            }
            if negative {
                put(MASK_D, &d);
                put(MASK_Y, &ry);
            }
            for (slot, x, y) in [(Q_X_CUBE, &qx, &qy), (R_X_CUBE, &rx, &ry)] {
                put(slot, &(x * x * x % p));
                put(slot + 1, &(y * y % p));
            }
            for (i, eq) in equations(self.p256).iter().enumerate() {
                let hint = eq.hints(&data, modulus(i), false);
                let offset = 512 + 4 * i;
                data[offset..offset + 4].copy_from_slice(&hint.to_le_bytes());
            }
            *data.last_mut().unwrap() = u8::from(negative);
        }
        let row = f.c.row(
            "ecdsa_inputs",
            || {
                let public = if self.p256 { 0 } else { 512 };
                let mut t = public_table("", public, INPUT_BITS - public);
                constrain_scalars(&mut t, n);
                for slot in [QX, QY, RX, RY, MINUS_Y] {
                    canonical(&mut t, wire(slot), 256, p);
                }
                canonical(&mut t, wire(SIGNED), 256, n);
                for (out, input) in [(MASK_D, D), (MASK_Y, RY)] {
                    for j in 0..256 {
                        t.constraints.push(SparseRow::product(
                            vec![(wire(out) + j, 1)],
                            NEGATIVE,
                            wire(input) + j,
                        ));
                    }
                }
                for (i, eq) in equations(self.p256).iter().enumerate() {
                    eq.constrain(&mut t, CARRIES + 32 * i as u32, modulus(i), 0);
                }
                t
            },
            &data,
        );
        let port = |slot| at(row, 256 * slot);
        f.c.pin(port(B), &data[32 * B..32 * (B + 1)]);
        let point = |slot, x, y, cube| {
            let x = f.from_port(port(slot), x);
            let y = f.from_port(port(slot + 1), y);
            f.c.copy((x.symmetric_square() * x).port, port(cube), 256);
            f.c.copy(y.symmetric_square().port, port(cube + 1), 256);
            Point { x, y }
        };
        Inputs {
            q: point(QX, qx, qy, Q_X_CUBE),
            nonce: point(RX, rx, ry, R_X_CUBE),
            r: self.scalar.from_port(port(R), r),
            s: self.scalar.from_port(port(S), s),
            d: self.scalar.from_port(port(D), d),
            e: self.scalar.var(e),
            signed: self.scalar.from_port(port(SIGNED), signed),
            minus_y: f.from_port(port(MINUS_Y), minus_y),
            inv,
        }
    }
}

fn split(bytes: &[u8; 64]) -> [Nat; 2] {
    [
        Nat::from_bytes_be(&bytes[..32]),
        Nat::from_bytes_be(&bytes[32..]),
    ]
}
