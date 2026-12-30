//! An exact W4A8 dot using unsigned product links. The matrix bytes
//! remain in their original low-nibble-first order for authentication.
use super::*;
use spliff_core::srel::WireLink;

const BIASED: u32 = END + 64;
const PRODUCTS: u32 = BIASED + 4 * WIDTH as u32;

pub(super) fn spec(table_id: u16, links: &mut Vec<WireLink>) -> TableSpec {
    let mut t = table("w4a8_product512", PRODUCTS + 12 * WIDTH as u32 - 2);
    let mut sum = Port::default();
    for i in 0..WIDTH as u32 {
        let w = 2 + 4 * i;
        let x = 2 + 4 * WIDTH as u32 + 8 * i;
        let a = BIASED + 4 * i;
        let out = PRODUCTS + 12 * i;
        // a = signed(w) + 8. The input already uses x = signed(x) + 128.
        let mut bias = Port::default();
        bias.word(w, 3, 1);
        bias.add(w + 3, -8);
        bias.add(1, 8);
        bias.word(a, 4, -1);
        bias.check(&mut t);
        links.push(WireLink::Product {
            table: table_id,
            a,
            b: x,
            out,
            a_bits: 4,
            b_bits: 8,
        });
        // (a - 8)(x - 128) = out - 128a - 8x + 1024.
        sum.word(out, 12, 1);
        sum.word(a, 4, -128);
        sum.word(x, 8, -8);
        sum.add(1, 1024);
    }
    super::super::finish_dot(&mut t, sum);
    t
}

pub(super) fn write(r: &mut Row, packed: &[u8], x: &[u8], before: i32, after: i32) {
    r.bytes(packed);
    r.bytes(x);
    r.put(before as u32 as u64, 32);
    r.put(after as u32 as u64, 32);
    for &b in packed {
        r.put((b ^ 0x88).into(), 8);
    }
    for (i, &b) in x.iter().enumerate() {
        let a = ((packed[i / 2] >> (4 * (i % 2))) & 15) ^ 8;
        r.put(u64::from(a) * u64::from(b), 12);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_signed_pairs() {
        let mut w = Witness::new("products", &[]);
        let mut links = vec![];
        let t = spec(0, &mut links);
        assert_eq!(links.len(), 512);
        assert_eq!(t.num_wires, 14402);
        assert!(t.constraints.iter().all(|g| g.is_linear()));
        w.table(t, 8, move |i, r| {
            let packed =
                std::array::from_fn::<_, { WIDTH / 2 }, _>(|j| (2 * i + j / 128) as u8 * 17);
            let x = std::array::from_fn::<_, WIDTH, _>(|i| i as u8);
            write(r, &packed, &x, 0, dot(&packed, &x));
        });
        for i in 0..8 {
            let bits = crate::tests::check_row(&w, 0, i);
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

    #[test]
    fn folded_product_links() {
        use spliff_core::{SpliffProof, TerminalProfile};
        let mut links = Vec::new();
        let mut w = Witness::new("w4a8-products", &[]);
        let t = spec(0, &mut links);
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
            PrivacyMode::ZkConstantTime,
            TerminalProfile::CompactZk,
        )
        .unwrap();
        assert!(!SpliffProof::from_bytes(&proof).unwrap().needs_replay());
        let vk = VerifierKey::from_srel(SrelBundle::decode(&w.srel.encode()).unwrap());
        assert!(vk.verify(&w.statement, &proof));
    }
}
