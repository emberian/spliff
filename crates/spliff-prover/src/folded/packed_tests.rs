use super::*;
use crate::stage1::public_planes;
use spliff_core::{srel::SparseRow, TableSpec};
use spliff_verify::links::fold::visit_v;

#[test]
fn mixed_grids_match_literal_sums_with_and_without_claim() {
    let mut tr = Transcript::new(&[18; 32], &[37; 32]);
    let n = 4096;
    let mut cols = vec![
        LinkColumn::Dense((0..n).map(|_| tr.draw_e4(b"a")).collect()),
        LinkColumn::Scalar(
            (0..n)
                .map(|i| if i % 7 < 2 { 0 } else { P60 - 1 })
                .collect(),
        ),
        LinkColumn::Dense((0..n).map(|_| tr.draw_e4(b"b")).collect()),
        LinkColumn::Dense(vec![tr.draw_e4(b"short")]),
    ];
    let terms = [vec![0, 1], vec![0, 2], vec![0, 1, 2], vec![2], vec![3, 3]].map(|cols| LinkPoly {
        coeff: tr.draw_e4(b"c"),
        cols,
    });
    let mut rounds = crate::links::grid::Rounds::default();
    for _ in 0..2 {
        let expected: Vec<_> = (0..=3)
            .map(|i| {
                let mut sum = E4::ZERO;
                for term in &terms {
                    let pairs = cols[term.cols[0]].len() / 2;
                    if pairs == 0 {
                        let v = cols[3].at(0);
                        sum = sum.add(
                            term.coeff
                                .mul(v)
                                .mul(v)
                                .mul(E4::ONE.sub(E4::from_scalar(i))),
                        );
                    }
                    for h in 0..pairs {
                        let product = term.cols.iter().fold(term.coeff, |prod, &j| {
                            let a = cols[j].at(2 * h);
                            let b = cols[j].at(2 * h + 1);
                            prod.mul(a.add(b.sub(a).scale(i)))
                        });
                        sum = sum.add(product);
                    }
                }
                sum
            })
            .collect();
        for claim in [None, Some(expected[0].add(expected[1]))] {
            let mut grid = vec![];
            rounds
                .evaluate(&mut grid, 3, claim, &terms, cols.as_slice())
                .unwrap();
            assert_eq!(grid, expected);
        }
        let x = tr.draw_e4(b"bind");
        for col in &mut cols {
            col.bind(x);
        }
    }
}

#[test]
fn public_planes_match_unaligned_statement_and_ignore_word_padding() {
    for (rows, ties) in [(1usize, 1usize), (33, 5), (64, 64), (47, 101), (63, 129)] {
        let offset = 7;
        let stride = ties.div_ceil(32);
        let mut words = vec![u32::MAX; rows * stride];
        let mut statement = vec![0u8; (offset + rows * ties).div_ceil(8)];
        let mut expected = vec![0u64; ties];
        for r in 0..rows {
            for i in 0..ties {
                let b = offset + r * ties + i;
                if (b * 37 + r) % 11 < 5 {
                    statement[b / 8] |= 1 << (b % 8);
                    expected[i] |= 1 << r;
                } else {
                    words[r * stride + i / 32] &= !(1 << (i % 32));
                }
            }
        }
        let mut planes = vec![u64::MAX; ties];
        public_planes(&mut planes, &words, &statement, offset).unwrap();
        assert_eq!(planes, expected);
        let last = offset + rows * ties - 1;
        statement[last / 8] ^= 1 << (last % 8);
        assert!(matches!(
            public_planes(&mut planes, &words, &statement, offset),
            Err(ProveError::InvalidRow)
        ));
    }
}

pub(super) fn sample(widths: &[u32], rows: &[usize], run: impl FnOnce(&mut PackedWitness<'_>)) {
    let s = SrelBundle {
        name: "packed".into(),
        tables: widths
            .iter()
            .map(|&num_wires| TableSpec {
                name: "bits".into(),
                num_wires,
                public_ties: 0,
                num_hints: 0,
                onehot_chunks: vec![],
                forward_schedule: vec![],
                constraints: vec![
                    SparseRow::linear(vec![(0, 1)]),
                    SparseRow::affine_bit(vec![(1, 1), (2, -1)]),
                    SparseRow::product(vec![(4, 1)], 2, 3),
                    SparseRow::bilinear_product(
                        vec![(2, 1), (4, -1)],
                        vec![(1, 1), (3, -1)],
                        vec![(2, 1)],
                    ),
                    SparseRow::bilinear_product(
                        vec![(4, 2), (4, -1)],
                        vec![(2, 2), (2, -1)],
                        vec![(3, 2), (3, -1)],
                    ),
                ],
            })
            .collect(),
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let l = crate::links::test_layout(&s, rows, &[]);
    let fl = FoldedLayout::new(&s, &l).unwrap();
    let mut seed = 0xd6e8_feb8_6659_fd93u64;
    let tables = rows
        .iter()
        .enumerate()
        .map(|(t, &n)| {
            let wr = fl.w_rings[t];
            let mut data = vec![0; fl.k * fl.p_cnt[t] * wr];
            for row in data.chunks_mut(wr).take(n) {
                for word in &mut *row {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *word = seed; // deliberately leave junk above num_wires
                }
                row[0] = (row[0] & !19) | 2 | (u64::from(row[0] & 12 == 12) << 4);
            }
            data
        })
        .collect();
    run(&mut PackedWitness {
        s: &s,
        l: &l,
        fl: &fl,
        tables,
        link_map: None,
    });
}

#[test]
fn folded_layout_separates_live_y_rows_and_z_digit_count() {
    sample(&[65], &[129], |pw| {
        assert_eq!(BIN1_R, 12 * PM60_D);
        for (k, digits) in [(1, 1), (128, 1), (256, 2), (1024, 2)] {
            let mut l = Layout::new(pw.s, pw.l.n.clone(), &[]).unwrap();
            l.k = k;
            let fl = FoldedLayout::new(pw.s, &l).unwrap();
            assert_eq!(fl.y_stride_rings, 16 * k);
            assert_eq!(fl.z_digits, digits);
            assert_eq!(fl.z_total, digits * TAU * fl.p_pad[0] * fl.w_pad_rings[0]);
        }
    });
}

#[test]
fn retained_b4_trees_cover_ragged_tables_and_share_key_prefixes() {
    use spliff_core::srel::{HotwireLinkSpec, Port, WireLink};
    use spliff_verify::b4_folded::{bundle_layout, coefficients};

    sample(&[65, 513, 129], &[17, 513, 65], |pw| {
        let mut s = pw.s.clone();
        s.hotwire = Some(HotwireLinkSpec {
            regions: vec![],
            bindings: vec![WireLink::Copy(Port(0, 0, 2), Port(1, 0, 2), 1)],
            virtual_reads: vec![],
        });
        let mut stmt = b"SPLIFF-APP\x01".to_vec();
        stmt.extend((s.name.len() as u32).to_le_bytes());
        stmt.extend(s.name.as_bytes());
        stmt.extend(0u64.to_le_bytes());
        for &n in &pw.l.n {
            stmt.extend((n as u64).to_le_bytes());
        }
        for wide in [false, true] {
            let (l, shapes) = bundle_layout(&s, pw.l.n.clone(), &stmt, wide).unwrap();
            let mut fl = FoldedLayout::with_shapes(&s, &l, Some(&shapes), 0).unwrap();
            let mode = PrivacyMode::ZkStructuralZeroSkip;
            assert!(retainable_b4_trees(&fl, mode));
            assert!(!retainable_b4_trees(&fl, PrivacyMode::ZkConstantTime));
            assert!(fl.c_total > fl.link_base);
            assert_eq!(fl.w0_ygz_levels[0].2 == PCS_BLOCK, wide);
            let key = b4_folded::linear_key(&shapes);
            assert!(shapes[1].stride() * shapes[1].pack > shapes[0].stride() * shapes[0].pack);
            for shape in &shapes {
                let single = coefficients(shape.stride() / B4_N * shape.pack);
                assert_eq!(&key[..single.len()], single);
                assert!(shape.aux.offset + shape.aux.len <= fl.z_total);
                assert!(shape.z.offset + shape.z.len <= fl.z_total);
            }
            fl.w0_z_levels[0].1 -= 1;
            assert!(!retainable_b4_trees(&fl, mode));
            fl.w0_z_levels[0].1 += 1;
            fl.w0_c_levels[0].2 = PCS_BLOCK / 2;
            assert!(!retainable_b4_trees(&fl, mode));
        }
    });
}

#[test]
fn tiled_bin1_matches_signed_bits() {
    let mut tr = Transcript::new(&[49; 32], &[51; 32]);
    sample(&[65, 513], &[139, 9], |pw| {
        for log in [pw.fl.log_j, 18, 24, 33] {
            let j = TensorBin1::new(&mut tr, log).unwrap();
            let y = pw.compute_y(&j).unwrap();
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if j.l3 >= 6 {
                let apple = crate::accelerate::tensor(pw.fl, &pw.tables, &j).unwrap();
                assert_eq!(apple, y, "Accelerate log={log}");
            }
            for a in [0, 1, 7, 8, pw.fl.k - 1] {
                for r in (0..BIN1_R).step_by(7) {
                    let mut want = 0;
                    for t in 0..pw.tables.len() {
                        for p in 0..pw.fl.p_cnt[t] {
                            let base = pw.fl.j_base(t, p);
                            for (w, &word) in pw.row_words(t, p, a).iter().enumerate() {
                                for bit in 0..64 {
                                    if word >> bit & 1 != 0 {
                                        want +=
                                            i32::from(j_entry(&j, r, base + (64 * w + bit) as u64));
                                    }
                                }
                            }
                        }
                    }
                    assert_eq!(y[a * BIN1_R + r], want, "log={log}, a={a}, r={r}");
                }
            }
        }
    });
}

#[test]
fn m4r_images_cross_tile_boundary() {
    sample(&[65], &[2049], |pw| {
        // Force one panel per commitment so the final live word starts
        // the second tile. A constant key selects the first word.
        let mut fl = pw.fl.clone();
        fl.c_pack[0] = 1;
        let witness = PackedWitness {
            s: pw.s,
            l: pw.l,
            fl: &fl,
            tables: std::mem::take(&mut pw.tables),
            link_map: None,
        };
        let mut key = vec![[0; PM60_D]; S1_RANK * S1_BLOCK];
        key[0][0] = 1;
        let images = witness.images_with(Stage1Key::Tables(&key));
        let rows = fl.c_panels(0) * fl.k;
        for i in [0, 2047, 2048, rows - 1] {
            let word = witness.tables[0][i * fl.w_rings[0]];
            assert_eq!(images[0][i], core::array::from_fn(|c| (word >> c) & 1));
        }
    });
}

#[test]
fn m4r_z_matches_reference() {
    use crate::binary::{FoldTable, TILE};
    let mut tr = Transcript::new(&[3; 32], &[9; 32]);
    for n in [1, 2, 4, 7, 8, 15, 128, 137, 257] {
        sample(&[63, 64, 513], &[n, n, n], |pw| {
            let k = pw.fl.k;
            let alpha = draw_alpha(&mut tr, k);
            let z = pw.compute_z(&alpha);
            assert_eq!(pw.compute_z_dense(&alpha).unwrap(), z);
            assert_eq!(pw.compute_z_wide(&alpha).unwrap(), z);
            let tables = FoldTable::build(&alpha);
            for (t, spec) in pw.s.tables.iter().enumerate() {
                let nw = spec.num_wires as usize;
                for (p, panel) in z[t].chunks_exact(nw).enumerate() {
                    let mut want = vec![[0i16; TAU]; nw];
                    let mut cols = vec![vec![0u64; nw.div_ceil(64)]; k];
                    for (a, coin) in alpha.iter().enumerate() {
                        for (w, row) in want.iter_mut().enumerate() {
                            let b = pw.wire_bit(t, p * k + a, w);
                            cols[a][w / 64] |= u64::from(b) << (w % 64);
                            let bit = i16::from(b);
                            for j in 0..TAU {
                                row[j] += bit * coin[j];
                            }
                        }
                    }
                    assert_eq!(panel, want, "n={n}, t={t}, p={p}");
                    let mut explicit = vec![[0i16; TAU]; nw];
                    for (i, dst) in explicit.chunks_mut(TILE).enumerate() {
                        for (table, group) in tables.iter().zip(cols.chunks(8)) {
                            table.columns(dst, group, i * TILE);
                        }
                    }
                    assert_eq!(explicit, want);
                }
            }
        });
    }
}

#[test]
fn fast_gram_matches_reference() {
    for n in [1, 2, 4, 8, 16, 128, 257] {
        sample(
            &[64, 31, 32, 63, 65, 133],
            &[n, n, n, 1, n, (n - 1).max(1)],
            |pw| {
                let k = pw.fl.k;
                let mut cols = vec![Vec::new(); k];
                for (a, col) in cols.iter_mut().enumerate() {
                    for (t, spec) in pw.s.tables.iter().enumerate() {
                        for p in 0..pw.fl.p_cnt[t] {
                            visit_v(
                                spec,
                                pw.fl.has_partial[t],
                                |i| i64::from(pw.wire_bit(t, p * k + a, i)),
                                |v| col.push(v as u64),
                            )
                            .unwrap();
                        }
                    }
                }
                let mut want = Vec::new();
                for (i, a) in cols.iter().enumerate() {
                    for b in &cols[..=i] {
                        want.push(a.iter().zip(b).map(|(x, y)| x * y).sum::<u64>());
                    }
                }
                assert_eq!(pw.compute_gram().unwrap(), want);
                assert_eq!(pw.gram_bands(1).unwrap(), want);
                if k > 1 {
                    pw.tables[3][1] = 1 << 33; // inactive - wire is negative
                    assert!(pw.compute_gram().is_none());
                    pw.tables[3][1] = 0;
                }
                pw.tables[0][0] = 2 | 16; // f=1 with both product inputs zero
                assert!(pw.compute_gram().is_none());
            },
        );
    }
}

#[test]
fn virtual_planes_match_signed_forms_and_reject_bad_carries() {
    fn virtual_bits(row: &SparseRow, planes: &[u64]) -> Option<Vec<u64>> {
        let mut out = vec![];
        crate::binary::virtual_bits(row, planes, |x| out.push(x))?;
        Some(out)
    }
    let (a, b, c) = (
        0xaaaa_aaaa_aaaa_aaaau64,
        0xcccc_cccc_cccc_cccc,
        0xf0f0_f0f0_f0f0_f0f0,
    );
    let mut planes = [a, b, c, a & b, (a & b) ^ ((a ^ b) & c)];
    let half = SparseRow::affine_bit(vec![(0, 1), (1, 1), (3, -2)]);
    let full = SparseRow::affine_bit(vec![(0, 1), (1, 1), (2, 1), (4, -2)]);
    assert_eq!(virtual_bits(&half, &planes), Some(vec![a ^ b]));
    assert_eq!(virtual_bits(&full, &planes), Some(vec![a ^ b ^ c]));
    let wide = SparseRow::product(vec![(0, -128), (3, 1), (0, 127), (0, 1)], 0, 1);
    assert_eq!(virtual_bits(&wide, &planes), Some(vec![a & b, a ^ b]));
    for k in [-128, -7, -1, 2, 127] {
        let invalid = SparseRow::affine_bit(vec![(0, k)]);
        assert!(virtual_bits(&invalid, &planes).is_none());
    }
    let product = SparseRow::bilinear_product(
        vec![(3, 1), (0, -128), (0, 127), (0, 1)],
        vec![(0, 2), (0, -1)],
        vec![(1, 2), (1, -1)],
    );
    assert_eq!(
        virtual_bits(&product, &planes),
        Some(vec![a, b, a & b, a ^ b])
    );
    planes[3] ^= 1 << 63;
    planes[4] ^= 1 << 63;
    for row in [&half, &full, &wide, &product] {
        assert!(virtual_bits(row, &planes).is_none());
    }
}

#[test]
fn gram_tile_reduces_before_lane_overflow() {
    let mut cols = vec![vec![u64::MAX; 8193]; 7];
    cols[5].fill(0x5555_5555_5555_5555);
    cols[6].fill(0xaaaa_aaaa_aaaa_aaaa);
    let mut want = vec![];
    for (i, a) in cols.iter().enumerate() {
        for b in &cols[..=i] {
            want.push(
                a.iter()
                    .zip(b)
                    .map(|(x, y)| u64::from((x & y).count_ones()))
                    .sum::<u64>(),
            );
        }
    }
    assert_eq!(crate::binary::gram(&cols), want);
}

#[test]
fn fast_address_matches_reference() {
    sample(&[768], &[2], |pw| {
        for projected in [false, true] {
            let mut map = vec![usize::MAX; 12];
            for (slot, i) in (1..=7).chain([11]).enumerate() {
                map[i] = slot;
            }
            pw.link_map = projected.then(|| vec![map.clone()]);
            for shift in 0..64 {
                for log_width in 0..=8 {
                    let base = 128 + shift;
                    let width = 1 << log_width;
                    let ptr = [
                        Chunk {
                            base_wire: base as u32,
                            log_width,
                        },
                        Chunk {
                            base_wire: 752,
                            log_width: 4,
                        },
                    ];
                    for selected in [None, Some(0), Some(width / 2), Some(width - 1), Some(width)] {
                        let mut row = [0u64; 12];
                        let mut set = |w: usize| row[w / 64] |= 1 << (w % 64);
                        set(base - 1);
                        set(base + width);
                        set(765);
                        if let Some(i) = selected {
                            if i == width {
                                set(base);
                                set(base + width - 1);
                            } else {
                                set(base + i);
                            }
                        }
                        pw.tables[0] = if projected {
                            let mut rows = vec![0; 16];
                            for (i, &slot) in map.iter().enumerate() {
                                if slot != usize::MAX {
                                    rows[8 + slot] = row[i];
                                }
                            }
                            rows
                        } else {
                            [[0; 12], row].concat()
                        };
                        let hits: Vec<_> = (0..width)
                            .filter(|i| {
                                let w = base + i;
                                row[w / 64] >> (w % 64) & 1 != 0
                            })
                            .collect();
                        let want = (hits.len() == 1).then(|| (13 * width + hits[0]) as u64);
                        assert_eq!(pw.address(0, 1, &ptr), want);
                    }
                }
            }
        }
    });
}

#[test]
fn parallel_link_histograms_match_row_order() {
    let n = 4103;
    sample(&[128], &[n], |pw| {
        let ptr = [Chunk {
            base_wire: 61,
            log_width: 5,
        }];
        let mut tr = Transcript::new(&[11; 32], &[5; 32]);
        let c = tr.draw_e4(b"c");
        let scale = tr.draw_e4(b"scale");
        let zeta = protocol::point(&mut tr, b"zeta", 5);
        let mut want = vec![E4::ZERO; 32];
        for (u, row) in pw.tables[0].chunks_exact_mut(2).take(n).enumerate() {
            let i = (u * 17) % 32;
            row.fill(0);
            row[(61 + i) / 64] = 1 << ((61 + i) % 64);
            row[0] |= 2 | ((u as u64 & 1) << 2);
            let v = if u % 2 == 0 { c } else { c.add(E4::ONE) };
            want[i] = want[i].add(v).add(scale.mul(v));
        }
        let terms = [E4::ONE, scale].map(|coeff| Index {
            t: 0,
            addr: &ptr,
            weight: Factor::W(vec![(1, c), (2, E4::ONE)]),
            target: Target::Coverage,
            coeff,
        });
        let lp = LinkProver {
            batches: None,
            pw,
            sparse: None,
            polys: vec![],
            rounds: Default::default(),
            columns: vec![],
            registers: vec![],
            partials: vec![],
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        pool.install(|| {
            let result = lp.histograms(&terms, &zeta).unwrap();
            assert_eq!(result.len(), 1);
            assert_eq!(result[0].0, E4::ONE);
            assert_eq!(result[0].1[0], want);
            assert!(lp.histograms(&terms, &zeta[..4]).is_none());
        });
    });
}
