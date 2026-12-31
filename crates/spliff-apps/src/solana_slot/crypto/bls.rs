//! FastFinal, min-pk POP. The epoch registry supplies keys with assumed
//! proofs of possession. Compilation checks encoding and subgroup membership.
//! No selected key, aggregate, hash point, line
//! coefficient or target-field value is embedded in the verification key.
use super::*;
use ark_bls12_381::{g2, Fq, Fq12, Fq2, Fq6, G1Affine, G2Affine};
use ark_ec::{hashing::curve_maps::wb::WBConfig, AffineRepr};
use ark_ff::{BigInteger, Field as ArkField, PrimeField};
use ark_serialize::CanonicalDeserialize;
use std::array::from_fn;

const ABS_X: u64 = 0xd201000000010000;
fn nat(x: Fq) -> Nat {
    Nat::from_bytes_le(&x.into_bigint().to_bytes_le())
}
fn fq(x: F<'_>) -> Fq {
    Fq::from_le_bytes_mod_order(&x.bytes())
}

#[derive(Clone, Copy)]
struct G1<'a>(F<'a>, F<'a>);
impl<'a> G1<'a> {
    fn fixed(f: &'a Field<'a>, p: G1Affine) -> Self {
        Self(f.constant(nat(p.x)), f.constant(nat(p.y)))
    }
    // The offset keeps the empty prefix finite. Reject exceptional
    // denominators with an inverse equation, including at offset removal.
    fn add(self, b: Self) -> Self {
        let slope = (b.1 - self.1) * (b.0 - self.0).inv();
        let x = slope.sq() - self.0 - b.0;
        Self(x, slope * (self.0 - x) - self.1)
    }
    fn on_curve(self) {
        self.1.sq().eq(self.0.sq() * self.0 + self.0.f.k(4));
    }
}
fn select() -> TableSpec {
    let mut t = table("", 1 + 2 * 768);
    let out = t.num_wires;
    let tmp = out + 768;
    t.num_wires = tmp + 1;
    for i in 0..768 {
        choose(&mut t, tmp, out + i, 2, 771 + i, 3 + i);
    }
    t.forward_schedule.push(BitSliceOp::Xor {
        dst: tmp,
        a: 0,
        b: 0,
    });
    linear(&mut t, [(tmp, 1)]);
    t
}
fn aggregate<'a>(
    f: &'a Field<'a>,
    selected: &[bool; 644],
    quorum: u16,
    voters: &[(u64, &[u8])],
) -> Result<G1<'a>> {
    let c = f.c;
    let g = G1Affine::generator();
    let mut acc = G1::fixed(f, g);
    for (i, (_, key)) in voters.iter().enumerate() {
        let pk = G1Affine::deserialize_compressed(*key).map_err(|_| "invalid epoch G1 key")?;
        if pk.is_zero() {
            return Err("infinite epoch key".into());
        }
        let key = G1::fixed(f, pk);
        let sum = acc.add(key);
        let next = if selected[i] { sum } else { acc };
        let mut writer = [0; 25];
        let mut r = Row {
            data: &mut writer,
            pos: 0,
        };
        r.put(selected[i] as u64, 1);
        for p in [acc, sum] {
            p.0.write(&mut r);
            p.1.write(&mut r);
        }
        let row = c.words("votor_bls_agg", select, &writer);
        c.copy(Port(quorum, 0, 2 + i as u32), row, 1);
        if i == 0 {
            c.copy(acc.0.port, at(row, 1), 384);
            c.copy(acc.1.port, at(row, 385), 384);
            // Every subsequent G1 input is the preceding mux output.
            copy_rows(&mut c.edges.borrow_mut(), at(row, 1537), Port(row.0, 1, 3),
                768, voters.len() - 1, 1);
        }
        c.copy(sum.0.port, at(row, 769), 384);
        c.copy(sum.1.port, at(row, 1153), 384);
        // Use the mux output on both paths. Never use a host-selected
        // edge, which would make the key depend on the signer bitmap.
        acc = G1(
            f.from_port(at(row, 1537), next.0.val()),
            f.from_port(at(row, 1921), next.1.val()),
        );
    }
    let pk = acc.add(G1::fixed(f, -g));
    pk.on_curve();
    Ok(pk)
}

#[derive(Clone, Copy)]
struct E<'a>(F<'a>, F<'a>);
impl<'a> E<'a> {
    fn fixed(f: &'a Field<'a>, x: Fq2) -> Self {
        Self(f.constant(nat(x.c0)), f.constant(nat(x.c1)))
    }
    fn hint(f: &'a Field<'a>, x: Fq2) -> Self {
        Self(f.var(nat(x.c0)), f.var(nat(x.c1)))
    }
    fn val(self) -> Fq2 {
        Fq2::new(fq(self.0), fq(self.1))
    }
    fn zero(f: &'a Field<'a>) -> Self {
        Self(f.k(0), f.k(0))
    }
    fn one(f: &'a Field<'a>) -> Self {
        Self(f.k(1), f.k(0))
    }
    fn eq(self, b: Self) {
        self.0.eq(b.0);
        self.1.eq(b.1);
    }
    fn twice(self) -> Self {
        self + self
    }
    fn sq(self) -> Self {
        Self(
            (self.0 - self.1) * (self.0 + self.1),
            (self.0 * self.1).twice(),
        )
    }
    fn conj(self) -> Self {
        Self(self.0, -self.1)
    }
    fn scale(self, k: F<'a>) -> Self {
        Self(self.0 * k, self.1 * k)
    }
    fn xi(self) -> Self {
        Self(self.0 - self.1, self.0 + self.1)
    }
    fn inv(self) -> Self {
        let f = self.0.f;
        let out = Self::hint(f, self.val().inverse().unwrap_or_default());
        (out * self).eq(Self::one(f));
        out
    }
}
impl Add for E<'_> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        Self(self.0 + b.0, self.1 + b.1)
    }
}
impl Sub for E<'_> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        Self(self.0 - b.0, self.1 - b.1)
    }
}
impl Neg for E<'_> {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
}
impl Mul for E<'_> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let [real, imag] = F::pair([self.0, self.1], [b.0, b.1], true);
        Self(real, imag)
    }
}

#[derive(Clone, Copy)]
struct G2<'a>(E<'a>, E<'a>);
impl<'a> G2<'a> {
    fn eq(self, b: Self) {
        self.0.eq(b.0);
        self.1.eq(b.1);
    }
    fn neg(self) -> Self {
        Self(self.0, -self.1)
    }
    fn on_curve(self) {
        let four = self.0 .0.f.k(4);
        self.1.sq().eq(self.0.sq() * self.0 + E(four, four));
    }
    fn step(self, other: Option<Self>) -> (Self, E<'a>) {
        let Self(x, y) = self;
        let (u, s) = match other {
            Some(Self(u, v)) => (u, (v - y) * (u - x).inv()),
            None => {
                let xx = x.sq();
                (x, (xx.twice() + xx) * y.twice().inv())
            }
        };
        let nx = s.sq() - x - u;
        (Self(nx, s * (x - nx) - y), s)
    }
    fn add(self, b: Self) -> Self {
        self.step(Some(b)).0
    }
    fn times_x(self) -> Self {
        let mut a = self;
        for i in (0..63).rev() {
            a = a.step(None).0;
            if ABS_X >> i & 1 != 0 {
                a = a.add(self);
            }
        }
        a.neg()
    }
    fn psi(self) -> Self {
        let f = self.0 .0.f;
        let xi = Fq2::new(Fq::ONE, Fq::ONE);
        let coeff = |d: u8| {
            E::fixed(
                f,
                xi.pow(((&f.p - 1u8) / d).to_u64_digits())
                    .inverse()
                    .unwrap(),
            )
        };
        Self(self.0.conj() * coeff(3), self.1.conj() * coeff(2))
    }
    fn clear(self) -> Self {
        // [x²-x-1]P + [x-1]psi(P) + psi²(2P)
        let xp = self.times_x();
        let psi = self.psi();
        xp.add(psi)
            .times_x()
            .add(xp.neg())
            .add(psi.neg())
            .add(self.neg())
            .add(self.step(None).0.psi().psi())
    }
}

// RFC 9380, sections 6.6.2, 6.6.3 and 8.8.2. Reject exceptional inputs
// outside these captures instead of leaving the choice of root free.
fn map<'a>(u: E<'a>) -> Result<G2<'a>> {
    let f = u.0.f;
    let a = E(f.k(0), f.k(240));
    let b = E(f.k(1012), f.k(1012));
    let z = E(-f.k(2), -f.k(1));
    let zu = z * u.sq();
    let t = zu.sq() + zu;
    let x1 = b * (t + E::one(f)) * (-a * t).inv();
    let x2 = zu * x1;
    let g = |x: E<'a>| (x.sq() + a) * x + b;
    let g1 = g(x1);
    let (xh, mut yh) = if let Some(y) = g1.val().sqrt() {
        (x1.val(), y)
    } else {
        // Compute the candidate in the witness field only. Both cases
        // must emit exactly the same circuit and fixed links.
        let v = x2.val();
        let gx2 = (v.square() + a.val()) * v + b.val();
        (v, gx2.sqrt().ok_or("SWU square root")?)
    };
    let parity = |v: Fq| v.into_bigint().is_odd();
    if parity(yh.c0) != parity(u.val().c0) {
        yh = -yh;
    }
    let x = E::hint(f, xh);
    let y = E::hint(f, yh);
    // g(x2) = (Z*u²)^3*g(x1), with Z nonsquare. For nonzero
    // g(x1) and u, exactly one candidate admits a square root.
    g1.inv();
    ((x - x1) * (x - x2)).eq(E::zero(f));
    y.sq().eq(g(x));
    u.0.inv();
    y.0.inv();
    f.c.copy(u.0.port, y.0.port, 1);
    let iso = <g2::Config as WBConfig>::ISOGENY_MAP;
    let poly = |coeff: &[Fq2]| {
        coeff
            .iter()
            .rev()
            .fold(E::zero(f), |v, &a| v * x + E::fixed(f, a))
    };
    let q = G2(
        poly(iso.x_map_numerator) * poly(iso.x_map_denominator).inv(),
        y * poly(iso.y_map_numerator) * poly(iso.y_map_denominator).inv(),
    );
    q.on_curve();
    Ok(q)
}

fn hash<'a>(f: &'a Field<'a>, xmd: &sha::Xmd, sha_table: u16, msg: Port) -> Result<G2<'a>> {
    let mut wide = [msg; 4];
    let [a, b, c, d] = from_fn(|i| {
        let mut bytes: [u8; 64] = xmd.bytes[i * 64..i * 64 + 64].try_into().unwrap();
        bytes.reverse();
        let (row, v) = f.reduce(&bytes);
        wide[i] = row;
        v
    });
    xmd.bind(f.c, sha_table, msg, wide);
    let h = map(E(a, b))?.add(map(E(c, d))?).clear();
    h.on_curve();
    Ok(h)
}

// Fp2[w]/(w^6 - (1+u)). Even coefficients form the low Fp6,
// odd coefficients the high Fp6 in the quadratic tower.
fn fp4_sq<'a>(x0: E<'a>, x1: E<'a>) -> (E<'a>, E<'a>) {
    let s0 = x0.sq();
    let s1 = x1.sq();
    (s0 + s1.xi(), (x0 + x1).sq() - s0 - s1)
}
fn fp6_add<'a>(a: [E<'a>; 3], b: [E<'a>; 3]) -> [E<'a>; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn fp6_sub<'a>(a: [E<'a>; 3], b: [E<'a>; 3]) -> [E<'a>; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn fp6_mul_v<'a>(a: [E<'a>; 3]) -> [E<'a>; 3] {
    [a[2].xi(), a[0], a[1]]
}
fn fp6_mul<'a>(x: [E<'a>; 3], y: [E<'a>; 3]) -> [E<'a>; 3] {
    let v0 = x[0] * y[0];
    let v1 = x[1] * y[1];
    let v2 = x[2] * y[2];
    let c0 = v0 + ((x[1] + x[2]) * (y[1] + y[2]) - v1 - v2).xi();
    let c1 = (x[0] + x[1]) * (y[0] + y[1]) - v0 - v1 + v2.xi();
    let c2 = (x[0] + x[2]) * (y[0] + y[2]) - v0 - v2 + v1;
    [c0, c1, c2]
}
fn fp6_mul_01<'a>(x: [E<'a>; 3], d0: E<'a>, d1: E<'a>) -> [E<'a>; 3] {
    let v0 = x[0] * d0;
    let v1 = x[1] * d1;
    let c0 = v0 + (x[2] * d1).xi();
    let c1 = (x[0] + x[1]) * (d0 + d1) - v0 - v1;
    let c2 = x[2] * d0 + v1;
    [c0, c1, c2]
}

#[derive(Clone, Copy)]
struct T<'a>([E<'a>; 6]);
impl<'a> T<'a> {
    fn one(f: &'a Field<'a>) -> Self {
        let mut out = [E::zero(f); 6];
        out[0] = E::one(f);
        Self(out)
    }
    fn split(self) -> ([E<'a>; 3], [E<'a>; 3]) {
        (
            [self.0[0], self.0[2], self.0[4]],
            [self.0[1], self.0[3], self.0[5]],
        )
    }
    fn combine(c0: [E<'a>; 3], c1: [E<'a>; 3]) -> Self {
        Self([c0[0], c1[0], c0[1], c1[1], c0[2], c1[2]])
    }
    fn eq(self, b: Self) {
        for (x, y) in self.0.into_iter().zip(b.0) {
            x.eq(y);
        }
    }
    fn conj(self) -> Self {
        Self(from_fn(|i| if i % 2 == 0 { self.0[i] } else { -self.0[i] }))
    }
    fn frob(self) -> Self {
        let f = self.0[0].0.f;
        let xi = Fq2::new(Fq::ONE, Fq::ONE);
        let root = xi.pow(((&f.p - 1u8) / 6u8).to_u64_digits());
        Self(from_fn(|i| {
            self.0[i].conj() * E::fixed(f, root.pow([i as u64]))
        }))
    }
    fn inv(self) -> Self {
        let f = self.0[0].0.f;
        let [a, b, c, d, e, g] = self.0.map(E::val);
        let z = Fq12::new(Fq6::new(a, c, e), Fq6::new(b, d, g))
            .inverse()
            .unwrap_or_default();
        let v = Self([z.c0.c0, z.c1.c0, z.c0.c1, z.c1.c1, z.c0.c2, z.c1.c2].map(|x| E::hint(f, x)));
        (v * self).eq(Self::one(f));
        v
    }
    fn sq(self) -> Self {
        let (a0, a1) = self.split();
        let ab = fp6_mul(a0, a1);
        let c0 = fp6_sub(
            fp6_sub(fp6_mul(fp6_add(a0, a1), fp6_add(a0, fp6_mul_v(a1))), ab),
            fp6_mul_v(ab),
        );
        let c1 = [ab[0].twice(), ab[1].twice(), ab[2].twice()];
        Self::combine(c0, c1)
    }
    // Granger-Scott squaring in the cyclotomic subgroup over
    // Fp4 = Fp2[y]/(y^2 - xi), Fp12 = Fp4[w]/(w^3 - y) with y = w^3.
    fn cyclotomic_sq(self) -> Self {
        let [t0, t1, t2, t3, t4, t5] = self.0;
        let (a0, a1) = fp4_sq(t0, t3);
        let (b0, b1) = fp4_sq(t1, t4);
        let (c0, c1) = fp4_sq(t2, t5);
        let yc0 = c1.xi();
        Self([
            (a0 - t0).twice() + a0,
            (yc0 + t1).twice() + yc0,
            (b0 - t2).twice() + b0,
            (a1 + t3).twice() + a1,
            (c0 - t4).twice() + c0,
            (b1 + t5).twice() + b1,
        ])
    }
    // Only called after the easy exponent, on the cyclotomic subgroup.
    fn exp_x(self) -> Self {
        let mut a = self;
        for i in (0..63).rev() {
            a = a.cyclotomic_sq();
            if ABS_X >> i & 1 != 0 {
                a = a * self;
            }
        }
        a.conj()
    }
    // The BLS12 final exponentiation chain used by ark-ec. Inversion
    // before the easy part is constrained by multiplication, so a zero
    // Miller output cannot be accepted.
    fn final_check(self) {
        let v = self.conj() * self.inv();
        let r = v.frob().frob() * v;
        let a = r.exp_x() * r.conj();
        let b = a.exp_x() * a.conj();
        let c = b.frob() * b.exp_x();
        let d = c.exp_x().exp_x() * c.frob().frob() * c.conj();
        (r * r.cyclotomic_sq() * d).eq(Self::one(self.0[0].0.f));
    }
    fn line(self, p: G1<'a>, r: &mut G2<'a>, q: Option<G2<'a>>) -> Self {
        let (next, slope) = r.step(q);
        // M-twist line at P. Denominators in Fp2 disappear in
        // the easy exponent. The nonzero slope divisors were proved.
        let d0 = slope * r.0 - r.1;
        let d1 = (-slope).scale(p.0);
        *r = next;
        let (a0, a1) = self.split();
        let m0 = fp6_mul_01(a0, d0, d1);
        let m1 = [a1[2].scale(p.1).xi(), a1[0].scale(p.1), a1[1].scale(p.1)];
        let m2 = fp6_mul_01(fp6_add(a0, a1), d0, E(d1.0 + p.1, d1.1));
        let c0 = fp6_add(m0, fp6_mul_v(m1));
        let c1 = fp6_sub(fp6_sub(m2, m0), m1);
        Self::combine(c0, c1)
    }
}
impl Mul for T<'_> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let (a0, a1) = self.split();
        let (b0, b1) = b.split();
        let m0 = fp6_mul(a0, b0);
        let m1 = fp6_mul(a1, b1);
        let m2 = fp6_mul(fp6_add(a0, a1), fp6_add(b0, b1));
        let c0 = fp6_add(m0, fp6_mul_v(m1));
        let c1 = fp6_sub(fp6_sub(m2, m0), m1);
        Self::combine(c0, c1)
    }
}

fn pairing<'a>(pk: G1<'a>, hash: G2<'a>, sig: G2<'a>) {
    let f = pk.0.f;
    let neg = G1::fixed(f, -G1Affine::generator());
    let mut m = T::one(f);
    let (mut h, mut s) = (hash, sig);
    for i in (0..63).rev() {
        m = m.sq().line(pk, &mut h, None).line(neg, &mut s, None);
        if ABS_X >> i & 1 != 0 {
            m = m.line(pk, &mut h, Some(hash)).line(neg, &mut s, Some(sig));
        }
    }
    // The same Miller running point gives [x]sig for the subgroup test.
    s.neg().eq(sig.psi());
    m.conj().final_check();
}

fn compressed(c: &Circuit, start: Port, x: F<'_>, sign: Port) {
    x.canonical();
    for j in 0..48 {
        c.copy(
            at(start, 8 * j),
            at(x.port, 8 * (47 - j)),
            if j == 0 { 5 } else { 8 },
        );
    }
    c.copy(at(start, 5), sign, 1);
    c.bit(at(start, 6), false);
    c.bit(at(start, 7), true);
}

pub(super) fn prove(
    c: &Circuit,
    cert: &Cert,
    msg: &[u8],
    voters: &[(u64, &[u8])],
    quorum: u16,
    xmd: &sha::Xmd,
    sha_table: u16,
) -> Result<Port> {
    let f = Field::new(
        c,
        "votor_fp",
        Nat::from_bytes_le(&Fq::MODULUS.to_bytes_le()),
        48,
    );
    let pk = aggregate(&f, &cert.selected, quorum, voters)?;
    let point = G2Affine::deserialize_compressed(&cert.sig[..])
        .map_err(|_| "invalid certificate signature encoding")?;
    if point.is_zero() {
        return Err("infinite BLS signature".into());
    }
    let sig = G2(E::hint(&f, point.x), E::hint(&f, point.y));
    sig.on_curve();
    // These two captures have y.c1 != 0, so the sort flag depends on
    // that coefficient. Reject the exceptional case explicitly.
    sig.1 .1.inv();
    let mut agg = pk.0.bytes();
    agg.reverse();
    agg[0] |= 128 | (u8::from((pk.1.val() << 1usize) > f.p) << 5);
    let bytes = [msg, cert.sig.as_slice(), &agg].concat();
    let vote = c.row(
        "votor_certificate",
        || {
            let mut t = public_table(8 * (43 + 96 + 48));
            for (i, b) in [(0, 1u8), (41, 50093u16 as u8), (42, (50093u16 >> 8) as u8)] {
                for j in 0..8 {
                    linear(&mut t, [(2 + i * 8 + j, 1), (1, -((b >> j & 1) as i8))]);
                }
            }
            t
        },
        &bytes,
    );
    let signature = at(vote, 43 * 8);
    compressed(c, signature, sig.0 .1, sig.1 .1.upper());
    for j in 0..48 {
        c.copy(
            at(signature, (48 + j) * 8),
            at(sig.0 .0.port, (47 - j) * 8),
            8,
        );
    }
    compressed(c, at(signature, 96 * 8), pk.0, pk.1.upper());
    let h = hash(&f, xmd, sha_table, vote)?;
    pairing(pk, h, sig);
    Ok(vote)
}
