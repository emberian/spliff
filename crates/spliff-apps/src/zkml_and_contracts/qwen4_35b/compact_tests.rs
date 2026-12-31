use super::*;
use crate::tests::check_row;

// Compare against the scalar masked scan, including construction
// of the sliced planes in the first-pass measurement.
fn check_private_selection(rows: &[router::Decision]) {
    let ids: Vec<_> = rows.iter().flat_map(|row| row.ids).collect();
    let width = SLOTS * router::SLOT_BITS + EXPERTS;
    let old = Inputs {
        rows: 64,
        width,
        write: |i: usize, r: &mut Row| {
            router::write_member(r, &ids[i * SLOTS..][..SLOTS], |r, id| {
                let mut selected = [0; 32];
                for v in 0..=255u8 {
                    let mask = 0u8.wrapping_sub(u8::from(v == id));
                    for (dst, &byte) in selected.iter_mut().zip(router::leaf(0, v)) {
                        *dst |= byte & mask;
                    }
                }
                r.bytes(&selected);
            });
        },
    };
    let mut reference = vec![0; 2 * width];
    let mut actual = vec![0; 2 * width];
    let before = median(|| old.fill_batch(0, 64, &mut [], &mut reference));
    let after = median(|| {
        let planes = router::private_planes(0, &ids);
        Planes::new(0, 64, &mut actual).copy_groups(width, &planes);
    });
    assert_eq!(reference, actual);
    eprintln!("64 private selections (ns) {before} -> {after}");
}

fn median(mut sample: impl FnMut()) -> u128 {
    let mut times = [0; 3];
    for t in &mut times {
        let now = std::time::Instant::now();
        sample();
        *t = now.elapsed().as_nanos();
    }
    times.sort_unstable();
    times[1]
}

fn time(w: &Witness, id: usize, start: u64, n: usize) -> u128 {
    let mut buf = vec![0; n.div_ceil(32) * w.srel.tables[id].num_hints as usize];
    median(|| {
        w.streams[id].fill_batch(start, n, &mut [], &mut buf);
        std::hint::black_box(&buf);
    })
}

fn check_products() -> Result<()> {
    use spliff_core::srel::WireLink::Product;
    for (bits, signed, wires) in [(4, false, 12546), (4, true, 13570), (8, false, 18690)] {
        let pack = 8 / bits as usize;
        let x: Vec<u8> = (0..WIDTH).map(|i| i as u8).collect();
        let mut weights: Vec<u8> = (0..WIDTH * 64 / pack)
            .map(|i| (i * 137 + i / 128) as u8)
            .collect();
        weights[..2].fill(0x11);
        let dot = if pack == 1 { dense::dot8 } else { dot };
        let y = weights
            .chunks_exact(WIDTH / pack)
            .flat_map(|w| dot(w, &x).to_le_bytes())
            .collect();
        let m = Arc::new(Mat::checked(weights, x, y, pack)?);
        let original = m.clone();
        let mut links = Vec::new();
        let t = products::tile_spec(0, &mut links, bits, signed);
        assert_eq!((t.num_wires, links.len()), (wires, 384));
        assert!(t.constraints.iter().all(|c| c.is_linear()));
        let mut w = Witness::new("tiles", &[]);
        w.table(t, 64, move |i, r| products::write_tile(&m, i, r, signed));
        if !signed {
            let mut old = Witness::new("scalar", &[]);
            old.table(products::spec(0, &mut vec![], bits), 64, move |i, r| {
                let start = i * WIDTH / pack;
                products::write(
                    r,
                    &original.weights[start..][..WIDTH / pack],
                    &original.x,
                    0,
                    original.prefixes[4 * i + 3],
                );
            });
            eprintln!(
                "64 W{bits}A8 rows (ns) {} -> {}",
                time(&old, 0, 0, 64),
                time(&w, 0, 0, 64)
            );
        }
        let valid = |row: &[bool]| {
            let word = |a: u32, n: u8| -> u64 {
                (0..n)
                    .map(|j| u64::from(row[a as usize + j as usize]) << j)
                    .sum()
            };
            links.iter().all(|&link| {
                let Product {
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
                word(a, a_bits) * word(b, b_bits) == word(out, a_bits + b_bits)
            })
        };
        for i in [0, 1, 3, 4, 31, 32, 63] {
            let row = check_row(&w, 0, i);
            assert!(valid(&row));
        }
        let mut z = check_row(&w, 0, 0);
        let Product { a, out, .. } = links[0] else {
            panic!()
        };
        let Product { out: next, .. } = links[3] else {
            panic!()
        };
        z[(a + bits) as usize] ^= true;
        assert!(!w.srel.tables[0].check_assignment(&z));
        z[(a + bits) as usize] ^= true;
        // Transfer one unit between two products. All four endpoint
        // equations still hold, so only the product bindings reject.
        z.swap(out as usize, next as usize);
        assert!(w.srel.tables[0].check_assignment(&z));
        assert!(!valid(&z));
    }
    Ok(())
}

#[test]
fn qwen_compact_witness() -> Result<()> {
    check_products()?;
    let mut lut = Witness::new("lut", &[]);
    lut.table(router::activation_spec(), 256, |i, r| {
        router::put_activations(r, [i as u8; 3])
    });
    for i in 0..256 {
        let mut row = check_row(&lut, 0, i);
        row[2] ^= true;
        assert!(!lut.srel.tables[0].check_assignment(&row));
    }
    eprintln!("LUT wires {}", lut.srel.tables[0].num_wires);

    let decisions: Vec<_> = (0..65)
        .map(|i| {
            let ids = std::array::from_fn(|j| (255 - 29 * j + i) as u8);
            let mut scores = [0; EXPERTS];
            for (j, id) in ids.iter().enumerate() {
                scores[*id as usize] = 1f32.to_bits() - j as u32;
            }
            router::Decision { scores, ids }
        })
        .collect();
    check_private_selection(&decisions[..64]);
    let routed = router_rows(decisions.clone(), false, false)?;
    let old = router_rows(decisions.clone(), true, true)?;
    let links = |w: &Witness| w.srel.hotwire.as_ref().unwrap().bindings.len();
    let stats = |w: &Witness| {
        let t = &w.srel.tables[1];
        (
            t.num_wires,
            t.forward_schedule
                .iter()
                .filter(|op| matches!(op, BitSliceOp::And { .. }))
                .count(),
            links(w),
        )
    };
    eprintln!(
        "65 routes (wires, ANDs, links) {:?} -> {:?}",
        stats(&old),
        stats(&routed)
    );
    // Expansion must give exactly the scalar BLAKE3 pins and copies,
    // including the partial second layer and odd tree levels.
    let expand = |w: &Witness| {
        let mut links: Vec<_> = w
            .srel
            .hotwire
            .as_ref()
            .unwrap()
            .bindings
            .iter()
            .flat_map(|&link| (0..link.repetitions()).map(move |i| link.instance(i).unwrap()))
            .collect();
        links.sort_unstable_by_key(|l| match *l {
            Copy(P(t, a, b), P(u, c, d), n) => (t, a, b, u, c, d, n, 0),
            Pin(P(t, a, b), n, v) => (t, a, b, u16::MAX, 0, 0, u16::from(n), v),
            _ => unreachable!(),
        });
        links
    };
    assert!(expand(&old) == expand(&routed));
    for i in [0, 31, 32, 63, 64] {
        let bytes = decisions[i].scores.map(u32::to_le_bytes);
        assert_eq!(
            &routed.statement[32 * i..][..32],
            blake3::hash(bytes.as_flattened()).as_bytes()
        );
        let mut z = check_row(&routed, 1, i as u64);
        let mut leaf = check_row(&routed, 2 + i / 64, (i % 64) as u64);
        assert_eq!(&z[router::HOT as usize..][..256], &leaf[2..258]);
        leaf[258] ^= true;
        assert!(!routed.srel.tables[2 + i / 64].check_assignment(&leaf));
        z[router::SCORES as usize + 30] ^= true;
        assert!(!routed.srel.tables[1].check_assignment(&z));
    }
    // Even with internally consistent one-hots and ID bytes, the
    // lower index wins a tie at the last selected score.
    let mut bad = Witness::new("tie", &[]);
    router::decisions(
        &mut bad,
        vec![router::Decision {
            scores: [0; EXPERTS],
            ids: [0, 1, 2, 3, 4, 5, 6, 8],
        }],
    );
    let mut h = vec![0; bad.srel.tables[0].num_hints as usize];
    bad.streams[0].fill_batch(0, 1, &mut [], &mut h);
    assert!(!bad.srel.tables[0]
        .check_forward_satisfies_matrix(&[], &h.iter().map(|&x| x != 0).collect::<Vec<_>>()));

    let winner = 561;
    let mut keys = vec![MIN; VOCAB];
    keys[winner] = MAX;
    keys[VOCAB - 1] = MAX;
    let greedy = greedy_rows(0, vec![(keys.clone(), winner)], false, false)?;
    let archive = greedy_rows(0, vec![(vec![], winner)], true, true)?;
    eprintln!(
        "greedy (wires, ANDs, links) {:?} -> {:?}",
        stats(&archive),
        stats(&greedy)
    );
    let mut reference = Witness::new("reference", &[]);
    reference.table(margin_table(true), GROUPS, move |i, r| {
        archived_group(r, &keys, winner, i)
    });
    for i in [0, winner / LANES, GROUPS - 1] {
        let mut row = check_row(&greedy, 1, i as u64);
        row[STRICT as usize] ^= true;
        assert!(!greedy.srel.tables[1].check_assignment(&row));
    }
    eprintln!(
        "2048 greedy rows (ns) {} -> {}",
        time(&reference, 0, 3, 2048),
        time(&greedy, 1, 3, 2048)
    );
    Ok(())
}
