//! Exact W4A8 and W8A8 dots using unsigned product links. The matrix bytes
//! remain in their original low-nibble-first order for authentication.
use super::*;
use spliff_core::srel::WireLink;

pub(super) fn end(bits: u32) -> u32 {
    2 + (bits + 8) * WIDTH as u32
}

pub(super) fn spec(table_id: u16, links: &mut Vec<WireLink>, bits: u32) -> TableSpec {
    assert!(matches!(bits, 4 | 8));
    let biased = end(bits) + 64;
    let products = biased + bits * WIDTH as u32;
    let shift = 1 << (bits - 1);
    let mut t = table(
        &format!("w{bits}a8_product512"),
        products + (bits + 8) * WIDTH as u32 - 2,
    );
    let mut sum = Port::default();
    for i in 0..WIDTH as u32 {
        let w = 2 + bits * i;
        let x = 2 + bits * WIDTH as u32 + 8 * i;
        let a = biased + bits * i;
        let out = products + (bits + 8) * i;
        let mut bias = Port::default();
        bias.word(w, bits - 1, 1);
        bias.add(w + bits - 1, -shift);
        bias.add(1, shift);
        bias.word(a, bits, -1);
        bias.check(&mut t);
        links.push(WireLink::Product {
            table: table_id,
            a,
            b: x,
            out,
            a_bits: bits as u8,
            b_bits: 8,
        });
        // (a - shift)(x - 128) = out - 128a - shift*x + 128*shift.
        sum.word(out, bits + 8, 1);
        sum.word(a, bits, -128);
        sum.word(x, 8, -shift);
        sum.add(1, 128 * shift);
    }
    super::super::finish_dot(&mut t, sum, end(bits));
    t
}

pub(super) fn write(r: &mut Row, packed: &[u8], x: &[u8], before: i32, after: i32) {
    debug_assert_eq!(x.len(), WIDTH);
    debug_assert!(packed.len() == WIDTH || packed.len() == WIDTH / 2);
    r.bytes(packed);
    r.bytes(x);
    r.put(before as u32 as u64, 32);
    r.put(after as u32 as u64, 32);
    let dense = packed.len() == WIDTH;
    let bias = u64::from_le_bytes([if dense { 0x80 } else { 0x88 }; 8]);
    for &word in packed.as_chunks::<8>().0 {
        r.put(u64::from_le_bytes(word) ^ bias, 64);
    }
    if dense {
        for (a, b) in packed.as_chunks::<4>().0.iter().zip(x.as_chunks::<4>().0) {
            let mut products = 0;
            for j in 0..4 {
                products |= (u64::from(a[j] ^ 128) * u64::from(b[j])) << (16 * j);
            }
            r.put(products, 64);
        }
    } else {
        for (&w, &[lo, hi]) in packed.iter().zip(x.as_chunks::<2>().0) {
            let a = w ^ 0x88;
            let low = u64::from(a & 15) * u64::from(lo);
            let high = u64::from(a >> 4) * u64::from(hi);
            r.put(low | (high << 12), 24);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_signed_pairs() {
        for width in [4, 8] {
            let mut w = Witness::new("products", &[]);
            let mut links = vec![];
            let t = spec(0, &mut links, width);
            assert_eq!(links.len(), WIDTH);
            assert_eq!(t.num_wires, if width == 4 { 14402 } else { 20546 });
            assert!(t.constraints.iter().all(|g| g.is_linear()));
            let rows = 1 << (width - 1);
            w.table(t, rows, move |i, r| {
                let x = std::array::from_fn::<_, WIDTH, _>(|j| j as u8);
                if width == 4 {
                    let packed = std::array::from_fn::<_, { WIDTH / 2 }, _>(|j| {
                        (2 * i + j / 128) as u8 * 17
                    });
                    write(r, &packed, &x, 0, dot(&packed, &x));
                } else {
                    let packed = std::array::from_fn::<_, WIDTH, _>(|j| (2 * i + j / 256) as u8);
                    write(r, &packed, &x, 0, dense::dot8(&packed, &x));
                }
            });
            for i in 0..rows {
                let bits = crate::tests::check_row(&w, 0, i as u64);
                let read = |base: u32, n: u8| -> u32 {
                    (0..n)
                        .map(|j| u32::from(bits[base as usize + j as usize]) << j)
                        .sum()
                };
                for &link in &links {
                    let WireLink::Product {
                        a,
                        b,
                        out,
                        a_bits,
                        b_bits,
                        ..
                    } = link
                    else {
                        panic!()
                    };
                    assert_eq!(
                        read(a, a_bits) * read(b, b_bits),
                        read(out, a_bits + b_bits)
                    );
                }
            }
        }
    }

    #[test]
    fn folded_product_links() {
        use spliff_core::{SpliffProof, TerminalProfile};
        let mut links = Vec::new();
        let mut w = Witness::new("w4a8-products", &[]);
        let t = spec(0, &mut links, 4);
        w.table(t, 128, |i, r| {
            let a = [i as u8 ^ 0x89; WIDTH / 2];
            let x = std::array::from_fn::<_, WIDTH, _>(|j| (i + j) as u8);
            write(r, &a, &x, 0, dot(&a, &x));
        });
        // A single public row provides the fixed-link region.
        let mut t = contracts::public_table("root", 32, 2);
        let ptr = pointer(&mut t, 34, 1);
        let id = w.output_table(t, 1, Some(vec![0; 4]), 1, |_, r| r.pointer(0, 1));
        links.push(WireLink::Copy(P(id, 0, 2), P(0, 0, END), 32));
        w.srel.hotwire = Some(HotwireLinkSpec {
            regions: vec![(id, ptr, vec![], vec![])],
            bindings: links,
            virtual_reads: vec![],
        });
        let proof = spliff_prover::try_prove_relation_with_profile(
            &spliff_cpu::CpuEngine::new(),
            &w.srel,
            &w.statement,
            &w.streams(),
            PrivacyMode::default(),
            TerminalProfile::CompactZk,
        )
        .unwrap();
        assert!(!SpliffProof::from_bytes(&proof).unwrap().needs_replay());
        let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
        assert!(vk.verify(&w.statement, &proof));
    }
}
