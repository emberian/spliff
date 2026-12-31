//! FastFinal, min-pk POP. The epoch registry supplies keys with assumed
//! proofs of possession. Compilation checks encoding and subgroup membership.
//! The verification key contains all shifted subsets, independent of
//! which validators signed. The aggregate and pairing inputs are linked.
use super::*;
use ark_bls12_381::{g2, Fq, Fq12, Fq2, Fq6, G1Affine, G1Projective, G2Affine};
use ark_ec::{hashing::curve_maps::wb::WBConfig, AffineRepr, CurveGroup};
use ark_ff::{BigInteger, CyclotomicMultSubgroup, Field as ArkField, PrimeField, Zero};
use ark_serialize::CanonicalDeserialize;
use num_bigint::BigInt;
use num_integer::Integer;
use std::{array::from_fn, sync::LazyLock};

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

const GROUP: usize = 8;
const FQ_BITS: usize = 384;
const VOTE_START: usize = 2 * FQ_BITS;

// Each new key supplies the high mask bit. Do all additions in projective
// coordinates, then normalize the whole table with one inversion.
fn subset_points(group: usize, voters: &[(u64, &[u8])], width: usize) -> Result<Vec<G1Affine>> {
    let generator = G1Affine::generator();
    let mut sums = Vec::with_capacity(1 << voters.len());
    sums.push(generator.mul_bigint([2 * group as u64 + 1]));
    for &(_, key) in voters {
        let pk = G1Affine::deserialize_compressed(key).map_err(|_| "invalid epoch G1 key")?;
        if pk.is_zero() {
            return Err("infinite epoch key".into());
        }
        for mask in 0..sums.len() {
            sums.push(sums[mask] + pk);
        }
    }
    // Each subset excludes at most one offset. Keep the groups' sequences
    // of odd multiples disjoint even if a key cancels the initial offset.
    while sums.iter().any(Zero::is_zero) {
        let step = generator.mul_bigint([2 * 644u64.div_ceil(width as u64)]);
        for sum in &mut sums {
            *sum += step;
        }
    }
    Ok(G1Projective::normalize_batch(&sums))
}

fn subset_table(group: usize, voters: &[(u64, &[u8])]) -> Result<(TableSpec, Vec<G1Affine>)> {
    let points = subset_points(group, voters, GROUP)?;
    // Hints are x, y, the rank bits in registry order, then one selector.
    let base = (VOTE_START + voters.len()) as u32;
    let mut t = table("", base + points.len() as u32);
    let chunk = OneHotChunkSpec {
        base_wire: 2 + base,
        log_width: voters.len() as u8,
    };
    decode_pointer(&mut t, &[chunk], 2 + VOTE_START as u32);
    t.onehot_chunks.push(chunk);

    let mut limbs: [Vec<_>; 24] = from_fn(|_| Vec::with_capacity(32 + 4 * points.len()));
    for (mask, p) in points.iter().enumerate() {
        let wire = chunk.base_wire + mask as u32;
        let words = p.x.into_bigint().0.into_iter().chain(p.y.into_bigint().0);
        let digits = words.flat_map(|w| [w as u32, (w >> 32) as u32]);
        for (terms, limb) in limbs.iter_mut().zip(digits) {
            // Signed byte digits, including any carry into bit 32.
            let mut value = i64::from(limb);
            while value != 0 {
                let shift = value.trailing_zeros();
                let digit = (value >> shift) as i8;
                terms.push((wire, digit, shift as u8));
                value -= i64::from(digit) << shift;
            }
        }
    }
    for (i, mut terms) in limbs.into_iter().enumerate() {
        let start = 2 + 32 * i as u32;
        terms.extend((0..32).map(|j| (start + j, -1, j as u8)));
        t.constraints.push(SparseRow::weighted(terms));
    }
    Ok((t, points))
}

mod registry;

fn aggregate<'a>(
    f: &'a Field<'a>,
    selected: &[bool; 644],
    quorum: u16,
    voters: &[(u64, &[u8])],
) -> Result<G1<'a>> {
    use rayon::prelude::*;
    if voters.len() != selected.len() {
        return Err("unexpected registry size".into());
    }
    // H = (0, 2) has order three, outside the prime-order subgroup S.
    // Every prefix is in H + S, so it is finite and cannot equal either
    // sign of a table entry in S. This rules out equal x for every bitmap.
    let h = G1Affine::new_unchecked(Fq::zero(), Fq::from(2u64));
    assert!(h.is_on_curve() && h + h == -h);
    let mut offset = h.into_group();
    let mut acc = G1::fixed(f, h);
    if f.c.registry_rom {
        (acc, offset) = registry::accumulate(f, selected, quorum, voters, acc, offset)?;
    } else {
        let tables = voters
            .par_chunks(GROUP)
            .enumerate()
            .map(|(i, keys)| subset_table(i, keys))
            .collect::<Result<Vec<_>>>()?;
        for (i, ((spec, points), votes)) in
            tables.into_iter().zip(selected.chunks(GROUP)).enumerate()
        {
            offset += points[0];
            let mask = votes
                .iter()
                .enumerate()
                .fold(0, |m, (b, &v)| m | (usize::from(v) << b));
            let x = nat(points[mask].x);
            let y = nat(points[mask].y);
            let mut writer = [0; (VOTE_START + GROUP + (1 << GROUP)).div_ceil(64)];
            let mut r = Row {
                data: &mut writer,
                pos: 0,
            };
            arithmetic::put_nat(&mut r, &x, FQ_BITS);
            arithmetic::put_nat(&mut r, &y, FQ_BITS);
            r.put(mask as u64, votes.len());
            r.select(mask, points.len());
            let words = r.pos.div_ceil(64);
            // The matrix is specific to these epoch keys. Only hints depend
            // on the mask, and both coordinates always use the same ports.
            let row =
                f.c.words(&format!("votor_bls_agg_{i}"), || spec, &writer[..words]);
            f.c.copy(
                Port(quorum, 0, 2 + (i * GROUP) as u32),
                at(row, VOTE_START),
                votes.len(),
            );
            acc = acc.add(G1(f.from_port(row, x), f.from_port(at(row, FQ_BITS), y)));
        }
    }
    // The opposite coset -H + S is disjoint from H + S. Equal x here
    // can only mean an infinite aggregate, rejected by the inverse check.
    let pk = acc.add(G1::fixed(f, -offset.into_affine()));
    pk.on_curve();
    Ok(pk)
}

#[test]
fn bls_subset_offset_cancellation() -> Result<()> {
    use ark_serialize::CanonicalSerialize;
    let g = G1Affine::generator();
    let mut key = vec![];
    (-g).serialize_compressed(&mut key).unwrap();
    // The first singleton would cancel the initial offset G.
    let (_, points) = subset_table(0, &[(1, &key[..]); 4])?;
    for (mask, point) in points.iter().enumerate() {
        assert!(!point.is_zero());
        assert_eq!(*point + g.mul_bigint([mask.count_ones() as u64]), points[0]);
    }
    Ok(())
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

// N = q^4 - q^2 + 1 = r H. Invert the entire root map on the subgroup
// of order H. Check coprimality with H directly, including the factor r
// of q - x, since gcd(q - x, N) = r alone would not rule out r^2 | N.
static ROOT_EXPONENT: LazyLock<Vec<u64>> = LazyLock::new(|| {
    let q = Nat::from(Fq::MODULUS);
    let r = Nat::from(ark_bls12_381::Fr::MODULUS);
    let q2 = &q * &q;
    let (h, rem) = (&q2 * &q2 - &q2 + 1u8).div_rem(&r);
    let q_minus_x = q + ABS_X;
    assert!(rem.is_zero() && q_minus_x.is_multiple_of(&r));
    let h = BigInt::from(h);
    let e = BigInt::from((q2 + 1u8) * q_minus_x).extended_gcd(&h);
    assert_eq!(e.gcd, BigInt::from(1));
    e.x.mod_floor(&h).to_u64_digits().1
});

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
    fn val(self) -> Fq12 {
        let [a, b, c, d, e, g] = self.0.map(E::val);
        Fq12::new(Fq6::new(a, c, e), Fq6::new(b, d, g))
    }
    fn hint(f: &'a Field<'a>, z: Fq12) -> Self {
        Self([z.c0.c0, z.c1.c0, z.c0.c1, z.c1.c1, z.c0.c2, z.c1.c2].map(|x| E::hint(f, x)))
    }
    fn inv(self) -> Self {
        let f = self.0[0].0.f;
        let v = Self::hint(f, self.val().inverse().unwrap_or_default());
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
    // Cyclotomic inputs only. The initial accumulator accounts for bit 63.
    fn pow_abs_x(self) -> Self {
        let mut a = self;
        for i in (0..63).rev() {
            a = a.cyclotomic_sq();
            if ABS_X >> i & 1 != 0 {
                a = a * self;
            }
        }
        a
    }
    fn final_check(self) {
        // The inverse equation excludes zero. The easy part puts m in
        // the cyclotomic group of order N, with final target m^H = 1.
        let v = self.conj() * self.inv();
        let m = v.frob().frob() * v;
        m.hard_check();
    }
    fn hard_check(self) {
        let f = self.0[0].0.f;
        let m = self.val();
        // Shape-only compilation uses zero scratch values. Always allocate
        // the same twelve canonical hints, even for the identity.
        let root = if m.is_zero() || m == Fq12::ONE {
            Fq12::ONE
        } else {
            m.cyclotomic_exp(&*ROOT_EXPONENT)
        };
        let c = Self::hint(f, root);
        // For any unitary c, u^N = c^((q^2+1)N) = c^(q^6+1) = 1.
        // This justifies cyclotomic squaring even for an untrusted hint.
        (c * c.conj()).eq(Self::one(f));
        let u = c.frob().frob() * c;
        // x is negative. Since r divides q - x, this forces m^H = 1.
        // Conversely, for m^H = 1 the inverse exponent above gives a root.
        let image = u.frob() * u.pow_abs_x();
        image.eq(self);

        #[cfg(any(debug_assertions, test))]
        if !m.is_zero() {
            assert_eq!(root * root.frobenius_map(6), Fq12::ONE);
            let u = root.frobenius_map(2) * root;
            let expected = u.frobenius_map(1) * u.cyclotomic_exp([ABS_X]);
            assert_eq!(image.val(), expected);
            if f.c.error.get().is_none() {
                assert_eq!(expected, m);
            }
        }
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

#[cfg(test)]
pub(super) fn check_miller(c: &Circuit, value: Fq12) {
    let f = Field::new(c, "bls", Nat::from(Fq::MODULUS), 48);
    T::hint(&f, value).final_check();
}

#[test]
fn bls_abs_x_and_hard_part_rows() {
    use ark_ff::UniformRand;
    use rand_chacha::{rand_core::SeedableRng, ChaCha20Rng};

    let z = Fq12::rand(&mut ChaCha20Rng::from_seed([172; 32]));
    let v = z.frobenius_map(6) * z.inverse().unwrap();
    let u = v.frobenius_map(2) * v;
    assert_eq!(ABS_X >> 63, 1);
    let circuit = Circuit::new(&Witness::new("bls", &[]));
    let f = Field::new(&circuit, "bls", Nat::from(Fq::MODULUS), 48);
    let actual = T::hint(&f, u).pow_abs_x().val();
    assert_eq!(actual, u.cyclotomic_exp([ABS_X]));
    assert_ne!(actual, actual.frobenius_map(6));

    // Count only the two hard parts on the same nontrivial H-torsion
    // input, with the Frobenius constants already allocated by the easy part.
    let m = T::hint(&f, u.cyclotomic_exp(ark_bls12_381::Fr::MODULUS));
    let _ = m.frob();
    let counts = || {
        let batches = circuit.batches.borrow();
        let count = |name| batches[circuit.table_id(name) as usize].len();
        let rows = batches.iter().map(Batch::len).sum::<usize>();
        (rows, count("bls_mul"), count("bls_pair"))
    };
    let start = counts();
    m.hard_check();
    let mid = counts();
    // Previous five signed chains, retained only as a unit-test baseline.
    fn exp_x(z: T<'_>) -> T<'_> {
        z.pow_abs_x().conj()
    }
    let a = exp_x(m) * m.conj();
    let b = exp_x(a) * a.conj();
    let c = b.frob() * exp_x(b);
    let d = exp_x(exp_x(c)) * c.frob().frob() * c.conj();
    (m * m.cyclotomic_sq() * d).eq(T::one(&f));
    let end = counts();
    assert_eq!(circuit.error.get(), None);
    let (before, after) = (end.0 - mid.0, mid.0 - start.0);
    eprintln!(
        "BLS hard part: {before} -> {after} rows ({:.2}x), Fp mul {} -> {}, Fp2 pair {} -> {}",
        before as f64 / after as f64,
        end.1 - mid.1, mid.1 - start.1, end.2 - mid.2, mid.2 - start.2
    );
    assert!(before > 4 * after);
    assert_eq!(mid.1 - start.1, 63 * 18);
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
    let point = if c.signatures == Signatures::Relation {
        G2Affine::generator()
    } else {
        G2Affine::deserialize_compressed(&cert.sig[..])
            .map_err(|_| "invalid certificate signature encoding")?
    };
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
            let mut t = if c.signatures == Signatures::Public {
                public_table(8 * (43 + 96 + 48))
            } else {
                crate::public_table("", 8 * 43, 8 * (96 + 48))
            };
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
