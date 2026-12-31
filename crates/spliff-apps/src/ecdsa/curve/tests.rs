use super::*;
use k256::elliptic_curve::Group;

#[test]
fn exceptional_additions() -> Result<()> {
    for p256 in [true, false] {
        let mut w = witness("ecdsa/add", 1)?;
        let c = Circuit::new(&w);
        let curve = Curve::new(&c, p256);
        let points = if p256 {
            let g = p256::ProjectivePoint::GENERATOR;
            [g, g.double(), g.double() + g].map(|p| p.to_encoded_point(false))
        } else {
            let g = k256::ProjectivePoint::GENERATOR;
            [g, g.double(), g.double() + g].map(|p| p.to_encoded_point(false))
        };
        let [q, twice, triple] = points.map(|p| Point {
            x: curve.base.var(Nat::from_bytes_be(p.x().unwrap())),
            y: curve.base.var(Nat::from_bytes_be(p.y().unwrap())),
        });
        let origin = curve.identity();
        let neg = Point { x: q.x, y: -q.y };
        let cases = [
            (q, q, twice),
            (q, neg, origin),
            (q, origin, q),
            (origin, q, q),
            (origin, origin, origin),
            (twice, q, triple),
        ];
        for (a, b, want) in cases {
            let sum = curve.add(a, b);
            sum.x.eq(want.x);
            sum.y.eq(want.y);
        }
        for (input, want) in [(q, twice), (origin, origin)] {
            let sum = curve.double(input);
            sum.x.eq(want.x);
            sum.y.eq(want.y);
        }
        let additions = cases.len();
        c.finish(&mut w)?;
        for (name, n) in [("ecdsa_add_ctrl", additions), ("ecdsa_dbl_ctrl", 2)] {
            let id = w.srel.tables.iter().position(|t| t.name == name).unwrap();
            let table = &w.srel.tables[id];
            for i in 0..n {
                let mut row = crate::tests::check_row(&w, id, i as u64);
                let end = 2 + table.num_hints as usize;
                for bit in [end - 1, end - 2, 2 + 256 * 9, 2 + 256 * 10, 2 + 256 * 4] {
                    row[bit] ^= true;
                    assert!(!table.check_assignment(&row));
                    row[bit] ^= true;
                }
            }
        }
    }
    Ok(())
}

// z=0 and r=s=x(G) recover Q=R=G. The two short scalars are both
// one. This exercises 63 leading zero windows, a cancellation in the
// joint table, every doubling of infinity and all 32 zero ROM digits.
#[test]
fn cancelling_signature() -> Result<()> {
    let g = k256::ProjectivePoint::GENERATOR.to_encoded_point(false);
    let mut sig = [0; 64];
    for half in sig.chunks_exact_mut(32) {
        half.copy_from_slice(g.x().unwrap());
    }
    let tx = Ethereum::recover([0; 32], sig, 27)?;
    assert_eq!(tx.public_key, g.as_bytes()[1..]);
    let w = secp256k1(&[tx])?;
    for (id, (table, stream)) in w.srel.tables.iter().zip(w.streams()).enumerate() {
        let (first, output, count) = match table.name.as_str() {
            "ecdsa_generator" => (0, 2, 32),
            // The table builder doubles -R and Q before the accumulator.
            "ecdsa_dbl_ctrl" => (2, 2 + 9 * 256, 126),
            // Two triples and nine mixed entries precede the additions.
            "ecdsa_add_ctrl" => (11, 2 + 9 * 256, 95),
            _ => continue,
        };
        assert_eq!(stream.total_rows(), first + count);
        for i in first..stream.total_rows() {
            let row = crate::tests::check_row(&w, id, i);
            assert!(row[output..output + 512].iter().all(|&b| !b));
        }
    }
    Ok(())
}

#[test]
fn input_and_window_constraints() -> Result<()> {
    for (p256, name) in [(true, "p256-passkey"), (false, "secp256k1")] {
        let w = batch(name, 1)?;
        // Include the arithmetic, hash and input tables in the budget.
        let wires: u64 = w
            .srel
            .tables
            .iter()
            .zip(w.streams())
            .map(|(t, s)| u64::from(t.num_wires) * s.total_rows())
            .sum();
        assert!(wires < 6_000_000, "{name}: {wires} wires");
        let links = w.srel.hotwire.as_ref().unwrap().bindings.len();
        assert!(links < 1_000, "{name}: {links} stored links");
        let c = Circuit::new(&w);
        let curve = Curve::new(&c, p256);
        let id = |name: &str| w.srel.tables.iter().position(|t| t.name == name).unwrap();
        let index = id("ecdsa_inputs");
        let t = &w.srel.tables[index];
        let row = crate::tests::check_row(&w, index, 0);
        let public = 2 + t.public_ties as usize;
        let end = public + t.num_hints as usize;
        for slot in 2..6 {
            let mut bad = row.clone();
            let start = 2 + 256 * slot;
            for j in 0..256 {
                bad[start + j] = curve.base.p.bit(j as u64);
            }
            assert!(t.checked_row(&bad[2..public], &bad[public..end]).is_none());
        }
        // A different curve RHS, signed ordinate or scalar sign must
        // fail even with the internal comparison wires regenerated.
        for bit in [2 + 256 * 6, 2 + 256 * 9, 2 + 256 * 15, end - 1] {
            let mut bad = row.clone();
            bad[bit] ^= true;
            assert!(t.checked_row(&bad[2..public], &bad[public..end]).is_none());
        }
        for (name, i, digit) in [("ecdsa_window16", 15, 1042), ("ecdsa_generator", 31, 514)] {
            let index = id(name);
            let mut row = crate::tests::check_row(&w, index, i);
            let t = &w.srel.tables[index];
            for bit in [digit, t.onehot_chunks[0].base_wire as usize] {
                row[bit] ^= true;
                assert!(!t.check_assignment(&row));
                row[bit] ^= true;
            }
        }
    }
    Ok(())
}

#[test]
fn square_limbs() -> Result<()> {
    use spliff_core::srel::WireLink;
    for p256 in [true, false] {
        let mut w = witness("ecdsa/square", 1)?;
        let c = Circuit::new(&w);
        let curve = Curve::new(&c, p256);
        let f = &curve.base;
        let inputs = [Nat::default(), Nat::from(1u8), &f.p - 1u8, &f.p >> 1usize];
        for x in &inputs {
            let y = f.var(x.clone()).symmetric_square();
            assert_eq!(y.val(), x.modpow(&Nat::from(2u8), &f.p));
        }
        c.finish(&mut w)?;
        let id = w
            .srel
            .tables
            .iter()
            .position(|t| t.name == "ecdsa_fp_square")
            .unwrap();
        for i in 0..inputs.len() {
            let mut row = crate::tests::check_row(&w, id, i as u64);
            let read = |start: u32, bits: u8| {
                (0..bits).fold(0u64, |acc, k| {
                    acc | (u64::from(row[start as usize + k as usize]) << k)
                })
            };
            let mut products = 0;
            for &link in &w.srel.hotwire.as_ref().unwrap().bindings {
                if let WireLink::Product {
                    table,
                    a,
                    b,
                    out,
                    a_bits,
                    b_bits,
                } = link
                {
                    assert_eq!(table as usize, id);
                    assert_eq!(
                        read(out, a_bits + b_bits),
                        read(a, a_bits) * read(b, b_bits)
                    );
                    products += 1;
                }
            }
            assert_eq!(products, 45);
            row[2 + 3 * 256] ^= true;
            assert!(!w.srel.tables[id].check_assignment(&row));
        }
    }
    Ok(())
}
