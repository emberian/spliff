//! Two exact polynomial identities for the terminal verifier. The fixed
//! matrix uses the ordinary PM60 slots. The short challenge times the
//! rounded root has a much smaller integer lift than a PM60 slot product.
use super::*;

// For output coefficient i in F_p[X]/(X^8-t), the coefficient multiplying
// A_j is z_(i-j) if i >= j and t*z_(8+i-j) otherwise. Precompute both
// versions once. The *same* fixed dot-product row can then serve every i
// and every radix digit, with the permutation fixed by the copy links.
const DIGIT: usize = 20;
const DIGITS: usize = 60 / DIGIT;

pub(super) fn lattice(
    g: &mut Graph,
    profile: TerminalProfile,
    key: &[Ring60],
    z: &[Bits],
    err: &[Bits],
) -> (Vec<Bits>, Vec<Bits>) {
    let cols = z.len() / 64;
    let rank = profile.rank();
    // Store each coefficient across all columns contiguously. Rotating a
    // slot then copies two runs per digit, independent of the column count.
    let a = |s: usize, r: usize, j: usize| key[r * cols + j % cols][8 * s + j / cols];
    // Compile the large fixed coefficient tables independently. Indexed
    // collection preserves the slot order used by the generated key.
    let first = g.stages.len();
    if g.record {
        use rayon::prelude::*;
        let dots: Vec<_> = (0..8)
            .into_par_iter()
            .map(|s| {
                Stage::new("matrix-dot", 1, |k| {
                    let v: Vec<_> = (0..cols * 8).map(|_| k.input(DIGIT)).collect();
                    for r in 0..rank {
                        let mut e = vec![];
                        for (j, b) in v.iter().enumerate() {
                            unsigned(&mut e, b, codec::centered(a(s, r, j)).into());
                        }
                        unsigned(&mut e, &k.input(60), -1);
                        k.residue(e);
                    }
                })
            })
            .collect();
        g.stages.extend(dots);
    }
    let zs: Vec<_> = z
        .chunks_exact(64)
        .map(|ring| ring_slots(g, ring, true, 0))
        .collect();
    let twisted: Vec<Vec<Bits>> = zs
        .iter()
        .map(|slots| {
            slots
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    // The constant coefficient never wraps.
                    if i % 8 == 0 {
                        vec![]
                    } else {
                        g.bits(mul60(TWISTS[i / 8], g.value(x)), 60)
                    }
                })
                .collect()
        })
        .collect();
    let tr = ring_transform_stage(g, "ring-tr-s32", 32, true, 0);
    for (ring, slots) in z.chunks_exact(64).zip(&zs) {
        g.call(
            tr,
            ring.iter()
                .step_by(8)
                .chain(slots.iter().step_by(8))
                .flatten()
                .copied(),
        );
    }
    // Batch columns in the same digit order as matrix-dot. The short
    // group has its own width, so it adds no padded products.
    const GROUP: usize = 8;
    let full = cols / GROUP * GROUP;
    for (start, end, width) in [(0, full, GROUP), (full, cols, cols - full)] {
        if start == end {
            continue;
        }
        let wrap = g.stage("matrix-wrap", 1, |k| {
            let inputs: Vec<Ext> = (0..width).map(|_| from_fn(|_| k.input(32))).collect();
            let [plain, wrapped] = from_fn(|_| {
                let mut v: Vec<Ext> = (0..width).map(|_| from_fn(|_| vec![])).collect();
                for s in 0..8 {
                    for _ in 0..DIGITS {
                        for col in &mut v {
                            col[s].extend(k.input(DIGIT));
                        }
                    }
                }
                v
            });
            for col in 0..width {
                k.check_transform(&inputs[col], &plain[col], true, 0);
                for (s, t) in TWISTS.into_iter().enumerate() {
                    let mut e = vec![];
                    unsigned(&mut e, &plain[col][s], codec::centered(t).into());
                    unsigned(&mut e, &wrapped[col][s], -1);
                    k.residue(e);
                }
            }
        });
        let mut args = Vec::with_capacity(width * 8 * (32 + 120));
        for base in (start..end).step_by(width) {
            for i in 1..8 {
                args.clear();
                for col in base..base + width {
                    args.extend(
                        z[64 * col + i..]
                            .iter()
                            .step_by(8)
                            .take(8)
                            .flatten()
                            .copied(),
                    );
                }
                for v in [&zs, &twisted] {
                    for s in 0..8 {
                        for d in 0..DIGITS {
                            for col in &v[base..base + width] {
                                args.extend_from_slice(&col[8 * s + i][d * DIGIT..(d + 1) * DIGIT]);
                            }
                        }
                    }
                }
                g.call(wrap, args.iter().copied());
            }
        }
    }
    let image = {
        let inputs: Vec<Ring60> = zs.iter().map(|v| from_fn(|i| g.value(&v[i]))).collect();
        let mut u = Vec::with_capacity(64 * rank);
        for (row, e) in key.chunks_exact(cols).zip(err.chunks_exact(64)) {
            let mut y = inner60(row, &inputs);
            transform_ring60(&mut y, true);
            for (v, b) in y.into_iter().zip(e) {
                let value = add60(v, signed60(i128::from(g.signed_value(b))));
                u.push(g.bits(value, 60));
            }
        }
        u
    };
    let mut parts = vec![vec![]; rank * 64];
    let mut args = Vec::with_capacity(cols * 8 * DIGIT + rank * 60);
    let mut acc = vec![0; rank];
    for s in 0..8 {
        for i in [7, 0, 1, 2, 3, 4, 5, 6] {
            for d in 0..DIGITS {
                args.clear();
                acc.fill(0);
                for j in 0..cols * 8 {
                    let v = if i >= j / cols { &zs } else { &twisted };
                    let b =
                        &v[j % cols][8 * s + (8 + i - j / cols) % 8][d * DIGIT..(d + 1) * DIGIT];
                    args.extend(b);
                    let val = g.value(b);
                    for (r, x) in acc.iter_mut().enumerate() {
                        *x += u128::from(a(s, r, j)) * u128::from(val);
                    }
                }
                // Fewer than 4096 products of a 60-bit weight and a
                // 20-bit digit fit exactly in one u128 accumulator.
                for (r, &x) in acc.iter().enumerate() {
                    let b = g.bits((x % u128::from(P60)) as u64, 60);
                    args.extend(&b);
                    parts[64 * r + 8 * s + i].extend(b);
                }
                g.call(first + s, args.iter().copied());
            }
        }
    }
    // Fuse digit recombination with the transform of u-e. Only the
    // nonce check needs the coefficient order.
    let combine = g.stage("matrix-image", 1, |k| {
        let u = k.ext();
        let e: [Bits; 8] = from_fn(|_| k.input(err[0].len()));
        for t in TWISTS {
            let mut f = vec![];
            for j in 0..8 {
                let c = i128::from(codec::centered(pow60(t, j as u64)));
                unsigned(&mut f, &u[j], c);
                signed(&mut f, &e[j], -c);
            }
            for d in 0..DIGITS {
                unsigned(&mut f, &k.input(60), -(1 << (DIGIT * d)));
            }
            k.residue(f);
        }
    });
    for r in 0..rank {
        for i in 0..8 {
            let row = [&image[..], err, &parts]
                .into_iter()
                .flat_map(|v| v[64 * r + i..].iter().step_by(8).take(8));
            g.call(combine, row.flatten().copied());
        }
    }
    (image, zs.into_iter().flatten().collect())
}

// Four pairwise coprime primes, each with a primitive 128th root.
// Every coefficient of c * root mod X^64+1 has absolute value strictly
// below 64 * 32 * 2^42 = 2^53. The signed 54-bit claim differs by less
// than 2^54. Equality at all odd powers in every field implies equality
// coefficient by coefficient over Z, before restoring the 18 dropped bits.
const FIELDS: [(i128, i128); 4] = [(16001, 523), (15361, 100), (15233, 42), (14593, 491)];
const _: () = {
    assert!(DROP_T == 18);
    assert!(FIELDS[0].0 * FIELDS[1].0 * FIELDS[2].0 * FIELDS[3].0 > 1 << 54);
};

impl Kernel {
    // Reduce weights individually before deriving the quotient. No
    // canonicality is needed for internal residues used only modulo m.
    pub(super) fn small_zero(&mut self, mut e: Form, m: i128) {
        let mut bound = 0;
        for (_, a) in &mut e {
            *a = (*a + m / 2).rem_euclid(m) - m / 2;
            bound += a.abs();
        }
        let bits = (bound / m).max(1).ilog2() as usize + 2;
        let q = self.divide(e.clone(), m, bits);
        signed(&mut e, &q, -m);
        self.zero(e);
    }

    pub(super) fn small_value(&mut self, mut e: Form, m: i128) -> Bits {
        let n = (m - 1).ilog2() as usize + 1;
        let v = self.hint(n);
        self.eval.push(Eval::Rem(v[0], n, e.clone(), m));
        unsigned(&mut e, &v, -1);
        self.small_zero(e, m);
        v
    }

    // The four congruences must use the very same signed lift.
    fn nonce_product(&mut self, fields: &[(i128, i128)]) -> [Bits; 64] {
        let c: [Bits; 64] = from_fn(|_| self.input(6));
        let t: [Bits; 64] = from_fn(|_| self.input(42));
        let y = from_fn(|_| self.input(54));
        for &(m, root) in fields {
            self.nonce_field(m, root, &c, &t, &y);
        }
        y
    }

    fn nonce_field(&mut self, m: i128, root: i128, c: &[Bits], t: &[Bits], y: &[Bits]) {
        let mut powers = [1; 128];
        for i in 1..128 {
            powers[i] = powers[i - 1] * root % m;
        }
        // Split i=8j+l. For fixed r mod 16, (root^r)^8 is
        // shared by eight evaluation points.
        for r in (1..16).step_by(2) {
            let mut inner = |v: &[Bits], twos: bool| -> Ext {
                from_fn(|l| {
                    let mut e = vec![];
                    for j in 0..8 {
                        let a = powers[(8 * j * r) % 128];
                        if twos {
                            signed(&mut e, &v[8 * j + l], a);
                        } else {
                            unsigned(&mut e, &v[8 * j + l], a);
                        }
                    }
                    self.small_value(e, m)
                })
            };
            let (cc, tt, yy) = (inner(c, true), inner(t, false), inner(y, true));
            for i in (r..128).step_by(16) {
                let eval = |a: &Ext| {
                    let mut e = vec![];
                    for (l, b) in a.iter().enumerate() {
                        unsigned(&mut e, b, powers[(i * l) % 128]);
                    }
                    e
                };
                let x = self.small_value(eval(&cc), m);
                let z = self.small_value(eval(&tt), m);
                let mut e = eval(&yy);
                unsigned(&mut e, &self.mul_unsigned(&x, &z), -1);
                self.small_zero(e, m);
            }
        }
    }
}

pub(super) fn nonce(
    g: &mut Graph,
    c: &[Bits],
    roots: &[Bits],
    high: &[Bits],
    image: &[Bits],
    drop: u32,
) {
    let check = g.stage("nonce-ntt", 1, |k| {
        let products = k.nonce_product(&FIELDS);
        for y in &products {
            let mut e = vec![];
            signed(&mut e, y, 1 << DROP_T);
            unsigned(&mut e, &k.input((60 - drop) as usize), 1 << drop);
            unsigned(&mut e, &k.input(60), -1);
            k.residue(e);
        }
    });
    let mut args = Vec::with_capacity(64 * (6 + 42 + 54 + 120 - drop as usize));
    args.extend(c.iter().flatten().copied());
    let challenge: [i64; 64] = from_fn(|j| i64::from((g.value(&c[j]) as i8) << 2 >> 2));
    for r in 0..roots.len() / 64 {
        let root = &roots[64 * r..64 * r + 64];
        let coeffs: [i64; 64] = from_fn(|i| g.value(&root[i]) as i64);
        args.truncate(64 * 6);
        args.extend(root.iter().flatten().copied());
        for i in 0..64 {
            let mut prod = 0i64;
            for (j, &a) in challenge.iter().enumerate() {
                let t = coeffs[(64 + i - j) % 64];
                prod += a * if j <= i { t } else { -t };
            }
            let y = g.bits(prod as u64, 54);
            args.extend(&y);
        }
        for j in 64 * r..64 * (r + 1) {
            args.extend(&high[j]);
            args.extend(&image[j]);
        }
        g.call(check, args.iter().copied());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn each_nonce_field_enforces_its_own_congruence() {
        // At all-maximum magnitude, coefficient 63 is just above -2^53.
        // Add a multiple of the other three primes to one coefficient.
        // Only the omitted prime can detect this different lift.
        let _guard = super::super::tests::lock();
        let mut g = Graph::new(true, SlotProduct::Ntt16);
        let checks = FIELDS.map(|field| {
            g.stage("nonce-ntt", 1, |k| {
                k.nonce_product(&[field]);
            })
        });
        let root = (1u64 << 42) - 1;
        for omitted in 0..=4 {
            let mut args = vec![];
            for _ in 0..64 {
                args.extend(g.bits(32, 6));
            }
            for _ in 0..64 {
                args.extend(g.bits(root, 42));
            }
            for i in 0..64 {
                let mut y = (62 - 2 * i) * 32 * root as i128;
                if i == 63 && omitted < 4 {
                    y += FIELDS
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != omitted)
                        .map(|(_, f)| f.0)
                        .product::<i128>();
                }
                args.extend(g.bits(y as u64, 54));
            }
            for stage in checks {
                g.call(stage, args.clone());
            }
        }
        let mut w = Witness::new("nonce-check", &[]);
        let data = Assignments::Private(vec![g.values]);
        for (idx, s) in g.stages.into_iter().enumerate() {
            s.emit(&mut w, &data);
            let t = &w.srel.tables[idx];
            for row in 0..=4 {
                let mut h = vec![0; t.num_hints as usize];
                w.streams()[idx].fill_batch(row, 1, &mut [], &mut h);
                let hints: Vec<_> = h.into_iter().map(|x| x == 1).collect();
                assert_eq!(t.checked_row(&[], &hints).is_some(), row as usize != idx);
            }
        }
    }

    #[test]
    fn distinct_nonce_fields() {
        for (i, (m, w)) in FIELDS.into_iter().enumerate() {
            assert!(FIELDS[..i].iter().all(|&(p, _)| p != m));
            assert!((2..=m.isqrt()).all(|d| m % d != 0));
            assert_eq!((0..64).fold(1, |x, _| x * w % m), m - 1);
        }
    }
}
