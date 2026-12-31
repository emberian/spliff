//! Affine Straus verification over both prime-order curves. No selector,
//! table address, denominator or scalar split is trusted to the host.
use super::*;
use k256::elliptic_curve::{bigint::Encoding, Curve as _};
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

mod affine;
mod inputs;
mod windows;
pub(super) use windows::finish;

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

    fn identity(&self) -> Point<'_> {
        // The scalar field already has a pinned constant table. Zero
        // has the same 256-bit encoding in both fields.
        let zero = self.base.from_port(self.scalar.k(0).port, Nat::default());
        Point { x: zero, y: zero }
    }

    pub fn verify<'a>(
        &'a self,
        key: &[u8; 64],
        nonce: Option<&[u8; 64]>,
        sig: &[u8; 64],
        z: F<'a>,
    ) -> (Point<'a>, Point<'a>, F<'a>) {
        let f = &self.scalar;
        let inputs::Inputs {
            q,
            nonce,
            r,
            s,
            d,
            e,
            signed,
            minus_y,
            inv,
        } = self.inputs(key, nonce, sig);
        for x in [d, e] {
            f.c.pin(at(x.port, 128), &[0; 16]);
        }
        d.inv();
        let t = f.var(signed.val() * z.val() * inv % &f.p);
        (signed * r).eq(e * s);
        (signed * z).eq(t * s);

        // Check e Q + t G - signed R = O. Since signed and s are units
        // in Fn this is equivalent to s R = z G + r Q.
        let minus_r = Point {
            x: nonce.x,
            y: minus_y,
        };
        let joint = self.joint(minus_r, q, d, e);
        let acc = self.fixed_sum(t, joint);
        let zero = self.identity();
        acc.x.eq(zero.x);
        acc.y.eq(zero.y);
        (q, nonce, r)
    }
}

#[cfg(test)]
mod tests;
