use super::*;
use spliff_core::{field::B4_RANK, srel::SparseRow, B4Ring, BitSliceOp::*};
use std::sync::atomic::{AtomicUsize, Ordering};

// Pin the deployed arithmetic checked by the Lean bridge at compile time.
const _: () = {
    use spliff_core::{b4::ROOTS, field::P60};
    use spliff_verify::{
        folded::{G_DIGITS, G_OFFSET, G_POWERS},
        tensor_bin1::R,
    };
    assert!(B4_RANK == 6 && spliff_core::B4_N == 256);
    assert!(b4::P[0] == 2_013_265_921 && b4::P[1] == 2_130_706_433);
    assert!(ROOTS[0] == 949_217_896 && ROOTS[1] == 665_670_555);
    assert!(P60 == (1 << 60) - 399 && G_DIGITS == 4);
    assert!(G_POWERS[0] == 1 && G_POWERS[1] == 1 << 15);
    assert!(G_POWERS[2] == 1 << 30 && G_POWERS[3] == 1 << 45);
    assert!(G_OFFSET == 16384 * (1 + (1 << 15) + (1 << 30) + (1 << 45)));
    assert!(panel::PROJECTIONS == 256 && R == 768);
};

#[cfg(any(target_os = "macos", all(target_os = "linux", target_arch = "x86_64")))]
pub(super) fn check_tensor_projection(project: impl FnOnce(usize, &[u32], &[u32]) -> Vec<i32>) {
    use spliff_verify::tensor_bin1::{TensorBin1, R};
    let t = TensorBin1::new(&mut spliff_core::Transcript::cascade(), 9).unwrap();
    let mut j = vec![0u32; 2 * R * 16];
    for r in 0..R {
        for i in 0..512 {
            let sign = t.s1[8 * r + i / 64] * t.s2[8 * r + i / 8 % 8] * t.b3[8 * r + i % 8];
            if sign != 0 {
                let row = r + usize::from(sign < 0) * R;
                j[row * 16 + i / 32] |= 1 << (i % 32);
            }
        }
    }
    let cols = [[0; 8], [u64::MAX; 8], [0x8080_fedc_2345_6701; 8]];
    let w: Vec<_> = cols
        .iter()
        .flatten()
        .flat_map(|&x| [x as u32, (x >> 32) as u32])
        .collect();
    let y = project(16, &j, &w);
    assert_eq!(y.len(), R * cols.len());
    for (c, bits) in cols.iter().enumerate() {
        for (r, expected) in t.apply_bits(bits, 512).into_iter().enumerate() {
            assert_eq!(y[r * cols.len() + c], expected, "row {r} column {c}");
        }
    }
}

struct Inputs(usize, AtomicUsize);
impl TableInputStream for Inputs {
    fn total_rows(&self) -> u64 {
        self.0 as u64
    }
    fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
        self.1.fetch_add(count, Ordering::SeqCst);
        for (i, x) in public.iter_mut().enumerate() {
            *x = (start as u32 + i as u32) >> 3;
        }
        let stride = count.div_ceil(32);
        for i in 0..count {
            for h in 0..3 {
                hints[h * stride + i / 32] |= (((start as u32 + i as u32) >> h) & 1) << (i % 32);
            }
        }
    }
}

fn spec() -> TableSpec {
    TableSpec {
        name: "unaligned".into(),
        num_wires: 13,
        public_ties: 1,
        num_hints: 3,
        onehot_chunks: vec![],
        constraints: vec![
            SparseRow::product(vec![(6, 1)], 3, 4),
            SparseRow::linear(vec![]),
        ],
        forward_schedule: vec![
            Hint {
                dst: 3,
                hint_idx: 0,
            },
            Hint {
                dst: 4,
                hint_idx: 1,
            },
            Hint {
                dst: 5,
                hint_idx: 2,
            },
            And { dst: 6, a: 3, b: 4 },
            Not { dst: 7, a: 2 },
            Maj3 {
                dst: 8,
                a: 3,
                b: 4,
                c: 5,
            },
            Xor { dst: 9, a: 5, b: 2 },
            SkipAdd {
                dst_lo: 10,
                dst_hi: 11,
                inputs: [2, 3, 4, 5, 6, 7, 8],
            },
            And {
                dst: 12,
                a: 1,
                b: 7,
            },
        ],
    }
}

pub(super) fn isas() -> Vec<Isa> {
    let mut v = vec![Isa::Scalar, Isa::detect()];
    #[cfg(target_arch = "x86_64")]
    if Isa::alder() {
        v.push(Isa::Alder);
    }
    #[cfg(target_arch = "x86_64")]
    if Isa::avx2() {
        v.push(Isa::Avx2);
    }
    v.dedup();
    v
}

#[test]
fn worker_releases_trace_and_products_on_unwind() {
    let result = std::panic::catch_unwind(|| {
        with_scratch(PrivacyMode::ZkConstantTime, |scratch, panel, products| {
            scratch.trace.w_buf.resize(64, u32::MAX);
            panel.alpha.push(42);
            panel.root = Some([1; 32]);
            products.z.push(-3);
            panic!("interrupted panel");
        });
    });
    assert!(result.is_err());
    with_scratch(PrivacyMode::ZkConstantTime, |scratch, panel, products| {
        assert!(scratch.trace.w_buf.is_empty());
        assert!(scratch.trace.w_buf.capacity() >= 64);
        assert!(panel.alpha.is_empty());
        assert!(panel.root.is_none());
        assert!(products.z.is_empty());
    });
}

#[test]
fn structural_scratch_is_reusable_until_a_constant_time_lease_ends() {
    with_scratch(PrivacyMode::default(), |scratch, _, products| {
        scratch.trace.w_buf = vec![17; 64];
        products.z = vec![-3];
    });
    with_scratch(PrivacyMode::ZkConstantTime, |scratch, _, products| {
        assert_eq!(scratch.trace.w_buf, [17; 64]);
        assert_eq!(products.z, [-3]);
    });
    with_scratch(PrivacyMode::default(), |scratch, _, products| {
        assert!(scratch.trace.w_buf.is_empty());
        assert!(products.z.is_empty());
    });
}

#[test]
fn public_planes_overwrite_dirty_words_and_pad_tails() {
    for rows in [1usize, 4, 31, 32, 33, 127] {
        for bits in [1usize, 4, 5, 31, 32, 33, 99] {
            let pitch = bits.div_ceil(32);
            let stride = rows.div_ceil(32);
            let input: Vec<_> = (0..rows * pitch)
                .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
                .collect();
            let mut out = vec![u32::MAX; stride * bits];
            panel::pack_public_planes(&input, rows, bits, &mut out);
            for b in 0..bits {
                for r in 0..stride * 32 {
                    let expected = if r < rows {
                        (input[r * pitch + b / 32] >> (b % 32)) & 1
                    } else {
                        0
                    };
                    assert_eq!((out[b * stride + r / 32] >> (r % 32)) & 1, expected);
                }
            }
        }
    }
}

#[test]
fn selector_checks_span_descriptors_and_tiles() {
    use spliff_core::OneHotChunkSpec;
    let mut t = spec();
    t.num_wires = 16385;
    t.onehot_chunks = vec![OneHotChunkSpec { base_wire: 1, log_width: 14 }];
    let stride = 65 * 8;
    let mut w = vec![0u32; 2 * stride];
    let check = |w: &[u32]| b4::check_selectors(&t, w, stride, 1, Some(1));
    assert!(std::panic::catch_unwind(|| check(&w)).is_err());
    w[0] = 2;
    check(&w);
    w[512] = 1;
    assert!(std::panic::catch_unwind(|| check(&w)).is_err());
    w[512] = 0;
    w[stride] = 2;
    assert!(std::panic::catch_unwind(|| check(&w)).is_err());

    let mut column = vec![0u64; 1025];
    column[1023] = 1 << 63;
    column[1024] = 1;
    let chunks = [OneHotChunkSpec { base_wire: 65535, log_width: 1 }];
    let result = global::commit_packed(&[column], 65537, &chunks, |_| panic!("invalid tile"));
    assert!(matches!(result, Err(spliff_prover::ProveError::InvalidRow)));
}

#[test]
fn stacked_columns_match_dense_across_key_tiles() {
    use spliff_prover::stage1::FoldedLayout;
    let bundle = spliff_core::SrelBundle {
        name: "stacked".into(),
        tables: vec![spec()],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    // Seventeen one-bit public rows, then the trailer with their count.
    let mut statement = vec![0u8; 3];
    statement.extend(b"SPLIFF-APP\x01");
    statement.extend((bundle.name.len() as u32).to_le_bytes());
    statement.extend(bundle.name.as_bytes());
    statement.extend(0u64.to_le_bytes());
    statement.extend(17u64.to_le_bytes());
    let (layout, shape) = spliff_verify::b4_folded::layout(&bundle, 17, &statement).unwrap();
    let mut fl = FoldedLayout::for_schedule(&bundle, &layout, Some(&shape)).unwrap();
    // Force a tile boundary inside a row and a missing final panel,
    // with a small number of columns for the independent dense reference.
    fl.k = 2;
    fl.w_rings[0] = 257;
    fl.p_cnt[0] = 3;
    fl.c_pack[0] = 4;
    let words: Vec<_> = (0..3 * 2 * 257)
        .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
        .collect();
    let mut columns = vec![vec![0; 4 * 260]; 2];
    for (r, row) in words.chunks_exact(257).enumerate() {
        let start = r / 2 * 260;
        columns[r % 2][start..start + 257].copy_from_slice(row);
    }
    let mode = PrivacyMode::ZkConstantTime;
    let expected = CpuEngine::scalar()
        .commit_binary_packed(&columns, 4 * 260 * 64, &[], mode)
        .unwrap();
    let engine = CpuEngine::new();
    assert_eq!(engine.packed_b4(&fl, &words, mode).unwrap(), expected);
    assert_eq!(
        engine
            .packed_b4(&fl, &words, PrivacyMode::default())
            .unwrap(),
        expected
    );
    fl.p_cnt[0] = usize::MAX / 2 + 1;
    assert!(engine.packed_b4(&fl, &[], mode).is_err());
}

#[test]
fn trace_rejects_invalid_schedules_before_reading() {
    let mut t = spec();
    t.forward_schedule.push(Not { dst: 2, a: 1 });
    let input = Inputs(1, AtomicUsize::new(0));
    let result = CpuEngine::new().trace_table(
        &t,
        &input,
        PrivacyMode::ZkConstantTime,
        &mut |_, _, _| panic!("unexpected trace"),
    );
    assert!(matches!(result, Err(spliff_prover::ProveError::InvalidRow)));
    assert_eq!(input.1.load(Ordering::Relaxed), 0);
}

#[test]
fn composite_sink_error_stops_before_the_next_window() {
    let mut fleet = composite::CompositeEngine::new(0);
    for _ in 0..2 {
        fleet.add(CpuEngine::new(), std::time::Duration::from_millis(1));
    }
    let input = Inputs(129 * 8192, AtomicUsize::new(0));
    let result = fleet.trace_table(
        &spec(),
        &input,
        PrivacyMode::ZkConstantTime,
        &mut |_, _, _| Err(spliff_prover::ProveError::InvalidRow),
    );
    assert!(matches!(result, Err(spliff_prover::ProveError::InvalidRow)));
    assert!(input.1.load(Ordering::Relaxed) < input.0);
}

#[test]
fn popcount_simd_all_weights_and_tail() {
    struct Counts;
    impl TableInputStream for Counts {
        fn total_rows(&self) -> u64 {
            517
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
            for r in 0..n {
                for i in 0..((start as usize + r) % 32) {
                    h[i * n.div_ceil(32) + r / 32] |= 1 << (r % 32);
                }
            }
        }
    }
    let mut t = TableSpec {
        name: "counts".into(),
        num_wires: 42,
        num_hints: 31,
        public_ties: 0,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: (0..31)
            .map(|i| Hint {
                dst: 2 + i,
                hint_idx: i,
            })
            .collect(),
    };
    t.forward_schedule.extend([
        PopCount {
            dst: 33,
            inputs: (2..17).collect(),
        },
        PopCount {
            dst: 37,
            inputs: (2..33).collect(),
        },
    ]);
    let s = Session::for_trace(&t, Counts.total_rows(), PrivacyMode::ZkConstantTime);
    let p = s.panel(0);
    let expected = trace::render(Isa::Scalar, &s, &p, &Counts);
    for isa in isas() {
        let (w, _) = trace::render(isa, &s, &p, &Counts);
        assert_eq!(w, expected.0, "{isa:?}");
        for r in 0..517 {
            let start = r / s.pack * s.stride * 32 + (r % s.pack) * 42 + 33;
            let got = (0..9).fold(0, |n, j| {
                let b = start + j;
                n | (((w[b / 32] >> (b % 32)) & 1) << j)
            });
            let count = (r % 32) as u32;
            assert_eq!(got, count.min(15) | (count << 4), "{isa:?} row {r}");
        }
    }
}

#[test]
fn trace_word_and_batch_tails() {
    for (width, rows) in [(31, 7), (32, 15), (33, 31), (65, 253), (1031, 517)] {
        let mut t = spec();
        t.num_wires = width;
        // Fill the last word, including the bit that may cross a row boundary.
        t.forward_schedule
            .extend((13..width).map(|dst| Not { dst, a: dst % 7 }));
        let input = Inputs(rows, AtomicUsize::new(0));
        let s = Session::for_trace(&t, input.total_rows(), PrivacyMode::ZkConstantTime);
        let p = s.panel(0);
        let expected = trace::render(Isa::Scalar, &s, &p, &input);
        for isa in isas() {
            let (w, v) = trace::render(isa, &s, &p, &input);
            assert_eq!(w, expected.0, "{isa:?} W width={width} rows={rows}");
            assert_eq!(v, expected.1, "{isa:?} V width={width} rows={rows}");
            for i in 0..rows {
                let bit = i / s.pack * s.stride * 32 + (i % s.pack + 1) * width as usize - 1;
                let source = [0, 1, i >> 3, i, i >> 1, i >> 2, i & (i >> 1)];
                let value = 1 ^ (source[((width - 1) % 7) as usize] & 1);
                assert_eq!((w[bit / 32] >> (bit % 32)) & 1, value as u32);
            }
        }
    }
}

#[test]
fn b4_all_quarter_patterns_and_lane_tails() {
    // Every possible combination of the four input bits of a fused
    // butterfly, with distinct lane data and a non-prefix ring list.
    let plan = b4::Plan::new(&panel::key(3));
    let mut w = vec![0; 17 * 24];
    for (c, words) in w.chunks_exact_mut(24).enumerate() {
        for i in 0..3 * 256 {
            let pattern = (i % 64 + 3 * c + i / 256) % 16;
            words[i / 32] |= (((pattern >> (i / 64 % 4)) & 1) as u32) << (i % 32);
        }
    }
    let reference = plan.commit(Isa::Scalar, &w, 24, &[2, 0]);
    for isa in isas() {
        for n in [3, 7, 8, 17] {
            let got = plan.commit(isa, &w[..n * 24], 24, &[2, 0]);
            assert!(got == reference[..n * B4_RANK], "{isa:?} columns={n}");
        }
    }
}

#[test]
fn dense_b4_extreme_factors_and_max_accumulation() {
    // Repeat one active ring to exercise the full MAC bound without a
    // 2048-ring key. Compute the expected sum from one scalar transform.
    let mut key = vec![B4Ring::default(); B4_RANK];
    let ring = &mut key[0];
    for (values, p) in [&mut ring.p1, &mut ring.p2].into_iter().zip(b4::P) {
        for (i, v) in values.iter_mut().enumerate() {
            *v = [0, 1, p / 2, p - 2, p - 1][i % 5];
        }
    }
    let plan = b4::Plan::for_rank(&key, 1);
    let words = [u32::MAX, 0, 0x5555_aaaa, 1, 3, 7, 0x8000_0000, u32::MAX];
    let active = [0; panel::MAX_WIDTH / spliff_core::B4_N];
    let mut expected = plan.commit(Isa::Scalar, &words, 8, &[0]);
    let ring = &mut expected[0];
    for (values, p) in [&mut ring.p1, &mut ring.p2].into_iter().zip(b4::P) {
        for v in values {
            *v = (u64::from(*v) * active.len() as u64 % u64::from(p)) as u32;
        }
    }
    for isa in isas() {
        assert!(plan.commit(isa, &words, 8, &active) == expected, "{isa:?}");
    }
}

#[test]
fn every_monomial_and_padding_match_the_dense_transform() {
    let plan = b4::Plan::for_rank(&panel::key(1), 1);
    let mut w = vec![0; 257 * 8];
    for bit in 0..256 {
        w[bit * 8 + bit / 32] = 1 << (bit % 32);
    }
    let expected = plan.commit_with_privacy(Isa::Scalar, &w, 8, &[0], PrivacyMode::ZkConstantTime);
    for isa in isas() {
        assert!(plan.commit(isa, &w, 8, &[0]) == expected, "{isa:?}");
    }
}

#[test]
fn compact_panel_matches_dense_with_virtual_rows_and_partial_selectors() {
    let mut t = spec();
    t.num_wires = 1025;
    t.onehot_chunks.push(spliff_core::OneHotChunkSpec {
        base_wire: 255,
        log_width: 9,
    });
    t.forward_schedule.extend([
        Not { dst: 255, a: 3 },
        And {
            dst: 766,
            a: 3,
            b: 1,
        },
        Not { dst: 1024, a: 1 },
    ]);
    let input = Inputs(197, AtomicUsize::new(0));
    let dense = Session::new(
        &t,
        input.total_rows(),
        &[13; 32],
        PrivacyMode::ZkConstantTime,
    );
    let sparse = Session::new(&t, input.total_rows(), &[13; 32], PrivacyMode::default());
    assert!(dense.compact.is_none() && dense.hot.chunks.is_empty());
    assert!(sparse.compact.as_ref().unwrap().gather && !sparse.plane_runs.is_empty());
    assert!(!sparse.gram_words.is_empty());
    let (p, want) = CpuEngine::scalar().execute_panel(&dense, 0, &input);
    for isa in isas() {
        let (q, got) = CpuEngine { isa }.execute_panel(&sparse, 0, &input);
        assert_eq!(got.gram, want.gram);
        assert_eq!(got.bin1, want.bin1);
        assert!(got.cm == want.cm);
        assert_eq!(q.root, p.root);
        assert_eq!(got.z, want.z);
    }
}

#[test]
fn fully_selected_panel_has_no_dense_remainder() {
    let mut t = spec();
    t.num_wires = 256;
    t.public_ties = 0;
    t.constraints.clear();
    t.forward_schedule.clear();
    t.onehot_chunks.push(spliff_core::OneHotChunkSpec {
        base_wire: 0,
        log_width: 8,
    });
    let input = Inputs(65, AtomicUsize::new(0));
    let s = Session::new(&t, input.total_rows(), &[27; 32], PrivacyMode::default());
    assert!(s.compact.as_ref().unwrap().gather);
    let (p, got) = CpuEngine::new().execute_panel(&s, 0, &input);
    for (i, &z) in got.z.iter().enumerate() {
        let expected = if i % 256 == 1 {
            i32::from(p.alpha[0])
        } else {
            0
        } + if i == 1 { i32::from(p.alpha[1]) } else { 0 };
        assert_eq!(z, expected);
    }
    for (row, out) in got.bin1.chunks_exact(2).enumerate() {
        let (pos, neg) = s.j.split_at(s.stride * panel::PROJECTIONS);
        let sign = |i: usize| {
            let j = row * s.stride + 8 * i;
            ((pos[j] >> 1) & 1) as i32 - ((neg[j] >> 1) & 1) as i32
        };
        assert_eq!(out, &[(0..64).map(sign).sum::<i32>(), sign(0)]);
    }
}

#[test]
fn sparse_b4_reuses_accumulators_across_modes() {
    let plan = b4::Plan::new(&panel::key(3));
    let mut w = vec![0; 17 * 24];
    // An empty middle ring, a mixed SIMD group, and a partial final group.
    w[3] = 1;
    w[16 * 24 + 23] = 1 << 31;
    let dense = PrivacyMode::ZkConstantTime;
    let skip = PrivacyMode::ZkStructuralZeroSkip;
    let expected = plan.commit_with_privacy(Isa::Scalar, &w, 24, &[0, 1, 2], dense);
    for isa in isas() {
        for mode in [skip, skip, dense, skip] {
            let got = plan.commit_with_privacy(isa, &w, 24, &[0, 1, 2], mode);
            assert!(got == expected, "{isa:?} {mode:?}");
        }
    }
}

#[test]
fn packed_trace_and_products() {
    let t = spec();
    let input = Inputs(1051, AtomicUsize::new(0));
    let s = Session::new(
        &t,
        input.total_rows(),
        &[42; 32],
        PrivacyMode::ZkConstantTime,
    );
    let mut p = s.panel(0);
    let scalar = CpuEngine::scalar().panel(&s, &mut p, &input);
    for isa in isas() {
        let (w, v) = trace::render(isa, &s, &p, &input);
        for i in 0..p.cols * s.pack {
            let [a, b, c, d] = [0, 1, 2, 3].map(|j| ((i >> j) & 1) as u32);
            let m = (a & b) | ((a ^ b) & c);
            let sum = a + b + c + d + (a & b) + (1 - d) + m;
            let expected = [
                0,
                1,
                d,
                a,
                b,
                c,
                a & b,
                1 - d,
                m,
                c ^ d,
                (sum >> 1) & 1,
                sum >> 2,
                1 - d,
            ];
            for (j, bit) in expected.into_iter().enumerate() {
                let pos = i / s.pack * s.stride * 32 + i % s.pack * 13 + j;
                assert_eq!(
                    w[pos / 32] >> (pos % 32) & 1,
                    bit * u32::from(i < p.rows),
                    "{isa:?} row {i}, bit {j}"
                );
            }
            let at = (i / s.pack) * s.vstride * 32 + (i % s.pack) * 15 + 13;
            assert_eq!(v[at / 32] >> (at % 32) & 1, (a & b) * u32::from(i < p.rows));
        }
        let z = CpuEngine { isa }.panel(&s, &mut p, &input);
        assert_eq!(z.z, scalar.z, "{isa:?} fold");
        assert_eq!(z.gram, scalar.gram, "{isa:?} Gram");
        assert_eq!(z.bin1, scalar.bin1, "{isa:?} projection");
        assert_eq!(z.cm, scalar.cm, "{isa:?} commitment");
        assert_eq!(
            z.gram[0],
            v[..s.vstride]
                .iter()
                .map(|x| x.count_ones() as i32)
                .sum::<i32>()
        );
    }
}

#[test]
fn odd_roots_match_polynomial_evaluation() {
    let mut key = vec![B4Ring::default(); B4_RANK];
    key[0].p1.fill(1);
    key[0].p2.fill(1);
    let p = b4::Plan::new(&key);
    let w = [0x81234678, 0xabcdef21, 1, 3, 0, 0, 0, 0x8000_0000];
    for isa in isas() {
        let c = p.commit(isa, &w, 8, &[0]);
        for ((q, psi), col) in b4::P
            .into_iter()
            .zip([949217896u64, 665670555])
            .zip([c[0].p1, c[0].p2])
        {
            let q = q as u64;
            let mut x = psi;
            for got in col {
                let mut y = 0;
                for j in (0..256).rev() {
                    y = (y * x + ((w[j / 32] >> (j % 32)) & 1) as u64) % q;
                }
                assert_eq!(got, y as u32);
                x = x * psi % q * psi % q;
            }
        }
    }
}

#[test]
fn ordered_panels_only_skip_public_zeros() {
    let mut t = spec();
    t.num_wires = 17;
    let n = panel::K * 64 + 1;
    let run = |engine: CpuEngine, mode| {
        let input = Inputs(n, AtomicUsize::new(0));
        let s = engine.prove_table_fused(3, &t, &input, &[31; 32], mode);
        assert_eq!(input.1.load(Ordering::SeqCst), n);
        assert_eq!(s.num_panels, 2);
        assert_eq!(
            s.telemetry.estimated_dram_bytes_moved,
            2 * (n as u64 * 17).div_ceil(8)
        );
        s.telemetry.assert_no_reread_regression();
        s
    };
    let a = run(CpuEngine::scalar(), PrivacyMode::ZkConstantTime);
    let b = run(CpuEngine::new(), PrivacyMode::ZkStructuralZeroSkip);
    assert_eq!(a.folded_z, b.folded_z);
    assert_eq!(a.folded_b4_cm, b.folded_b4_cm);
    assert_eq!(a.panel_commitments_digest, b.panel_commitments_digest);
}

#[test]
fn alpha_binds_all_three_products() {
    let t = spec();
    let s = Session::new(&t, 777, &[93; 32], PrivacyMode::ZkConstantTime);
    let mut p = s.panel(0);
    assert!(p.alpha.is_empty());
    let mut cm = vec![B4Ring::default(); p.cols * B4_RANK];
    let mut gram = vec![0; p.cols * p.cols];
    let mut y = vec![0; p.cols * panel::PROJECTIONS];
    s.bind(&mut p, &cm, &gram, &y);
    let a = p.alpha.clone();
    cm[0].p2[255] = 1;
    s.bind(&mut p, &cm, &gram, &y);
    assert_ne!(a, p.alpha);
    cm[0].p2[255] = 0;
    gram[3] = 7;
    s.bind(&mut p, &cm, &gram, &y);
    assert_ne!(a, p.alpha);
    gram[3] = 0;
    y[1] = -3;
    s.bind(&mut p, &cm, &gram, &y);
    assert_ne!(a, p.alpha);
    y[1] = 0;
    s.bind(&mut p, &cm, &gram, &y);
    assert_eq!(a, p.alpha);
}

#[test]
fn wide_gram_and_projection_tails() {
    for stride in [1, 8, 15, 16, 17, 93, 2048] {
        let w: Vec<u32> = (0..stride * 11)
            .map(|i| (i as u32).wrapping_mul(0x97db3799))
            .collect();
        let a: Vec<i8> = (0..11).map(|i| (i * 121) as i8).collect();
        let counts = product::counts(Isa::Scalar, &w, &w, stride);
        let folded = product::fold(Isa::Scalar, &w, stride, &a);
        for isa in isas() {
            assert_eq!(counts, product::counts(isa, &w, &w, stride));
            assert_eq!(folded, product::fold(isa, &w, stride, &a));
        }
    }
}

#[test]
fn fold_matches_committing_integer_column() {
    let t = spec();
    let input = Inputs(panel::K * 64 + 97, AtomicUsize::new(0));
    let state =
        CpuEngine::new().prove_table_fused(1, &t, &input, &[3; 32], PrivacyMode::ZkConstantTime);
    let rings = state.folded_z.len().div_ceil(256);
    let lifted = spliff_core::b4::BlockKey::new(rings);
    spliff_prover::bridge::Bridge::checked(&lifted, &state).expect("exact integer lift");
    let mut bad = state.clone();
    bad.folded_z[0] += 1;
    assert!(spliff_prover::bridge::Bridge::checked(&lifted, &bad).is_err());
    let key = panel::key(rings);
    for (q, psi, second) in [
        (b4::P[0] as i64, 949217896i64, false),
        (b4::P[1] as i64, 665670555i64, true),
    ] {
        let mut x = psi;
        for slot in 0..256 {
            let mut expected = [0; B4_RANK];
            for (ring, chunk) in state.folded_z.chunks(256).enumerate() {
                let v = chunk
                    .iter()
                    .rev()
                    .fold(0i64, |a, &z| (a * x + z as i64).rem_euclid(q));
                for (rank, y) in expected.iter_mut().enumerate() {
                    let k = &key[ring * B4_RANK + rank];
                    let a = if second { k.p2[slot] } else { k.p1[slot] };
                    *y = (*y + v * a as i64) % q;
                }
            }
            for (got, y) in state.folded_b4_cm.iter().zip(expected) {
                assert_eq!(if second { got.p2[slot] } else { got.p1[slot] }, y as u32);
            }
            x = x * psi % q * psi % q;
        }
    }
}

#[test]
fn wide_panel_budget_and_structural_mask() {
    for width in [
        2, 255, 65536, 65537, 131072, 131073, 262144, 262145, 310488, 524288,
    ] {
        let cols = panel::panel_cols(width);
        let height = width * (65536 / width).clamp(1, 64);
        assert!(cols * height.div_ceil(256) * 32 <= 2 << 20);
    }
    let mut t = spec();
    t.num_wires = 65537;
    t.forward_schedule.push(Hint {
        dst: 65536,
        hint_idx: 2,
    });
    let s = Session::new(&t, 129, &[7; 32], PrivacyMode::ZkStructuralZeroSkip);
    assert_eq!(s.panel(0).active, [0, 256]);
    assert_eq!(s.panel(1).rows, 1);
    assert_eq!(s.pack, 1);
    assert_eq!(
        s.plan.key[..256 * 2 * b4::SLOTS],
        b4::Plan::new(&panel::key(256)).key
    );
}

#[test]
fn empty_and_linear_tables() {
    let t = TableSpec {
        name: "linear".to_string(),
        num_wires: 2,
        public_ties: 0,
        num_hints: 0,
        onehot_chunks: vec![],
        constraints: vec![SparseRow::linear(vec![])],
        forward_schedule: vec![],
    };
    struct Empty(u64);
    impl TableInputStream for Empty {
        fn total_rows(&self) -> u64 {
            self.0
        }
        fn fill_batch(&self, _: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            assert!(n > 0 && p.is_empty() && h.is_empty());
        }
    }
    let empty =
        CpuEngine::new().prove_table_fused(0, &t, &Empty(0), &[2; 32], PrivacyMode::ZkConstantTime);
    assert_eq!(empty.num_panels, 0);
    assert!(empty.folded_z.iter().all(|&x| x == 0));
    let s = Session::new(&t, 199, &[2; 32], PrivacyMode::ZkStructuralZeroSkip);
    let mut p = s.panel(0);
    let result = CpuEngine::new().panel(&s, &mut p, &Empty(199));
    assert_eq!(
        result.gram,
        vec![64, 64, 64, 7, 64, 64, 64, 7, 64, 64, 64, 7, 7, 7, 7, 7]
    );
    assert!(result.z.iter().step_by(2).all(|&x| x == 0));
}

#[test]
fn full_mebibyte_witness_reaches_traffic_gate() {
    let mut t = spec();
    t.num_wires = 65536;
    let stream = Inputs(128, AtomicUsize::new(0));
    let state = CpuEngine::new().prove_table_fused(
        0,
        &t,
        &stream,
        &[8; 32],
        PrivacyMode::ZkStructuralZeroSkip,
    );
    assert_eq!(stream.1.load(Ordering::SeqCst), 128);
    assert_eq!(state.telemetry.total_witness_bits, 8 << 20);
    assert_eq!(state.telemetry.estimated_dram_bytes_moved, 2 << 20);
    state.telemetry.assert_no_reread_regression();
}

#[test]
fn composite_order_and_tail() {
    use composite::CompositeEngine;
    let t = spec();
    for rows in [0, 19, 8192 * 4 + 53] {
        let input = Inputs(rows, AtomicUsize::new(0));
        let run = |engine: &dyn FusedTableEngine| {
            engine.prove_table_fused(2, &t, &input, &[31; 32], PrivacyMode::ZkConstantTime)
        };
        let expected = run(&CpuEngine::new());
        let mut e = CompositeEngine::new(3);
        e.add(CpuEngine::scalar(), std::time::Duration::from_secs(60));
        let got = run(&e);
        assert_eq!(
            expected.panel_commitments_digest,
            got.panel_commitments_digest
        );
        assert_eq!(expected.folded_z, got.folded_z);
        assert_eq!(expected.folded_b4_cm, got.folded_b4_cm);
        assert_eq!(input.1.load(Ordering::SeqCst), rows * 2);
        assert_eq!(e.last_stats()[3].panels, 0);
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
#[ignore = "requires HRX, IRON and XDNA 2"]
fn xdna2_parity() {
    let npu = xdna2::Xdna2::try_new().unwrap();
    let weights: Vec<_> = (0..257 * 256).map(|i| (i * 137 + i / 257) as u8).collect();
    let inputs: Vec<_> = (0..3 * 512).map(|i| (i * 51 + i / 21) as u8).collect();
    let got = npu.expert(&weights, &inputs, 512).unwrap();
    for (i, row) in weights.chunks_exact(256).enumerate() {
        for (j, x) in inputs.chunks_exact(512).enumerate() {
            let y: i32 = x
                .iter()
                .enumerate()
                .map(|(k, &a)| {
                    let nibble = row[k / 2] >> (4 * (k % 2));
                    i32::from((nibble << 4) as i8 >> 4) * (i32::from(a) - 128)
                })
                .sum();
            assert_eq!(got[i * 3 + j], y);
        }
    }
    let mut e = composite::CompositeEngine::new(0);
    e.add(npu, std::time::Duration::from_millis(25));
    let mut t = spec();
    t.num_wires = 1031;
    let input = Inputs(128 * 63 + 103, AtomicUsize::new(0));
    let run = |engine: &dyn FusedTableEngine| {
        engine.prove_table_fused(2, &t, &input, &[77; 32], PrivacyMode::ZkStructuralZeroSkip)
    };
    let expected = run(&CpuEngine::new());
    let got = run(&e);
    assert_eq!(got.folded_z, expected.folded_z);
    assert_eq!(got.folded_b4_cm, expected.folded_b4_cm);
    assert_eq!(
        got.panel_commitments_digest,
        expected.panel_commitments_digest
    );
}

#[test]
fn failed_worker_cancels_a_blocked_tail() {
    use composite::{CompositeEngine, Lane, PanelWorker};
    use std::time::Duration;
    struct Fault;
    impl PanelWorker for Fault {
        fn label(&self) -> &'static str {
            "fault"
        }
        fn run(
            &self,
            _: &Session,
            _: &dyn TableInputStream,
            lane: &mut Lane<'_>,
        ) -> Result<(), String> {
            lane.process(1, |_| Err("device lost".into()))
        }
    }
    let mut e = CompositeEngine::new(1);
    e.add(Fault, Duration::from_micros(1));
    let input = Inputs(8192 * 2, AtomicUsize::new(0));
    let err = e
        .try_prove_table(1, &spec(), &input, &[7; 32], PrivacyMode::ZkConstantTime)
        .unwrap_err();
    assert!(err.contains("device lost"));
    assert_eq!(input.1.load(Ordering::SeqCst), 0);
}

#[test]
fn affine_planes_match_signed_sums() {
    let mut t = spec();
    let forms = [
        vec![],
        vec![(3, 1), (4, 1), (6, -2)],
        vec![(3, 1), (4, 1), (5, 1), (8, -2)],
        vec![(1, 1), (3, -1), (4, -1), (6, 2)],
        vec![(3, -128), (3, 127), (3, 2), (4, 0)],
        vec![(5, 87), (5, 86), (5, -109), (5, -63)],
    ];
    t.constraints = forms.iter().cloned().map(SparseRow::affine_bit).collect();
    for rows in [1, 31, 64, 65, 255, 513, 1031] {
        let input = Inputs(rows, AtomicUsize::new(0));
        let s = Session::for_trace(&t, input.total_rows(), PrivacyMode::ZkConstantTime);
        let p = s.panel(0);
        for isa in isas() {
            let (w, v) = trace::render(isa, &s, &p, &input);
            for i in 0..p.cols * s.pack {
                let offset = |stride, width| i / s.pack * stride * 32 + i % s.pack * width;
                let base = offset(s.stride, t.num_wires as usize);
                let out = offset(s.vstride, s.cone.rows.len()) + t.num_wires as usize;
                for (j, terms) in forms.iter().enumerate() {
                    let sum: i32 = terms
                        .iter()
                        .map(|&(idx, k)| {
                            let bit = base + idx as usize;
                            i32::from(k) * ((w[bit / 32] >> (bit % 32)) & 1) as i32
                        })
                        .sum();
                    let bit = out + j;
                    assert_eq!(
                        ((v[bit / 32] >> (bit % 32)) & 1) as i32,
                        sum,
                        "{isa:?} row {i}/{rows} form {j}"
                    );
                }
            }
        }
    }
}

#[test]
fn affine_planes_reject_non_boolean_sums() {
    // The only bad lane is the last live bit of a partial tile.
    struct Tail;
    impl TableInputStream for Tail {
        fn total_rows(&self) -> u64 {
            543
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], hints: &mut [u32]) {
            if start + n as u64 == self.total_rows() {
                for plane in hints.chunks_exact_mut(n.div_ceil(32)) {
                    plane[(n - 1) / 32] = 1 << ((n - 1) % 32);
                }
            }
        }
    }
    for terms in [
        vec![(3, -1)],
        vec![(3, 3)],
        vec![(3, -127)],
        vec![(3, -128)],
        vec![(3, 1), (4, 1), (0, -2)],
        vec![(3, 1), (4, 1), (5, 1), (0, -2)],
    ] {
        let mut t = spec();
        t.constraints = vec![SparseRow::affine_bit(terms)];
        let s = Session::for_trace(&t, Tail.total_rows(), PrivacyMode::ZkConstantTime);
        let p = s.panel(0);
        for isa in isas() {
            let err = std::panic::catch_unwind(|| trace::render(isa, &s, &p, &Tail))
                .expect_err("accepted a non-Boolean tail");
            assert_eq!(err.downcast_ref::<&str>(), Some(&"non-Boolean affine row"));
        }
    }
}

#[test]
fn affine_integer_cone_and_ordered_roots() {
    let mut t = spec();
    t.constraints.push(SparseRow::affine_bit(vec![
        (1, 1),
        (3, -1),
        (4, -1),
        (6, 2),
    ]));
    let stream = Inputs(65, AtomicUsize::new(0));
    let s = Session::new(&t, 65, &[4; 32], PrivacyMode::ZkConstantTime);
    let (p, products) = CpuEngine::new().execute_panel(&s, 0, &stream);
    let (w, v) = trace::render(Isa::Scalar, &s, &p, &stream);
    for i in 0..65 {
        let off = (i / s.pack) * s.vstride * 32 + (i % s.pack) * 16 + 15;
        assert_eq!(
            v[off / 32] >> (off % 32) & 1,
            u32::from((i & 1) == (i >> 1 & 1))
        );
    }
    assert_ne!(w, v);
    assert_eq!(products.gram[1], products.gram[2]);
    let mut bytes = Vec::new();
    panel::encode(
        |part| bytes.extend_from_slice(part),
        &p,
        &products.cm,
        &products.gram,
        &products.bin1,
    );
    assert_eq!(
        bytes.len(),
        16 + 4 * (p.cols * 3072 + p.cols * p.cols + 256 * p.cols)
    );
    assert_eq!(
        blake3::keyed_hash(&s.seed, &bytes).as_bytes(),
        p.root.as_ref().unwrap()
    );
    let chain = |a, b| {
        let mut h = composite::PanelChain::new(s.seed);
        h.push(a);
        h.push(b);
        h.finish()
    };
    let root = p.root.unwrap();
    assert_ne!(chain(root, [0; 32]), chain([0; 32], root));
}

#[test]
fn gather_matches_dense_across_rings_and_partial_rows() {
    use spliff_core::{b4::OneHotPlan, OneHotChunkSpec};
    let mut t = spec();
    t.num_wires = 817;
    t.onehot_chunks = vec![
        OneHotChunkSpec {
            base_wire: 31,
            log_width: 8,
        },
        OneHotChunkSpec {
            base_wire: 501,
            log_width: 8,
        },
    ];
    let hot = OneHotPlan::new(&t, 2);
    let stride = hot.mask.len();
    let mut w = vec![0; stride * 7];
    for (i, c) in w.chunks_exact_mut(stride).enumerate() {
        c[0] = 0x104;
        for r in 0..if i == 6 { 1 } else { 2 } {
            for x in [31 + ((i * 85 + r) % 256), 501 + (i * 43 + r) % 256] {
                let b = r * 817 + x;
                c[b / 32] |= 1 << (b % 32);
            }
        }
    }
    let sel = b4::Selectors::new(&w, &hot).unwrap();
    let j: Vec<_> = (0..stride * 2 * 19)
        .map(|i| (i as u32).wrapping_mul(0x93754869))
        .collect();
    let dense = product::counts(Isa::Scalar, &j, &w, stride);
    let (a, b) = dense.split_at(dense.len() / 2);
    assert_eq!(
        sel.project(&j, &hot),
        a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>()
    );
    let plan = b4::Plan::new(&panel::key(stride / 8));
    let active: Vec<_> = (0..(stride / 8) as u32).collect();
    assert!(
        plan.commit(Isa::detect(), &w, stride, &active)
            == plan.commit_with_privacy(
                Isa::Scalar,
                &w,
                stride,
                &active,
                PrivacyMode::ZkConstantTime
            )
    );
}

#[test]
fn fused_ring_matches_ordered_scalar_and_direct_reduction() {
    let mut t = spec();
    t.num_wires = 17;
    t.constraints.push(SparseRow::affine_bit(vec![
        (1, 1),
        (3, -1),
        (4, -1),
        (6, 2),
    ]));
    let rows = 10 * panel::K * 64 + 35;
    let mode = PrivacyMode::ZkConstantTime;
    let seed = [71; 32];
    let inputs = Inputs(rows, AtomicUsize::new(0));
    let scalar = CpuEngine::scalar();
    let s = Session::new(&t, rows as u64, &seed, mode);
    let mut ordered = Reduction::new(&s, 4, scalar.name());
    for i in 0..s.count {
        let (p, products) = scalar.execute_panel(&s, i, &inputs);
        ordered.push(&s, &p, products);
    }
    let expected = ordered.finish(&s, 0.);
    assert_eq!(expected.num_panels, 11);
    for (threads, engine) in [(1, scalar), (2, CpuEngine::new()), (3, CpuEngine::new())] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let got = pool.install(|| engine.prove_table_fused(4, &t, &inputs, &seed, mode));
        assert_eq!(expected.folded_z, got.folded_z);
        assert_eq!(expected.folded_b4_cm, got.folded_b4_cm);
        assert_eq!(
            expected.panel_commitments_digest,
            got.panel_commitments_digest
        );
        assert_eq!(
            expected.telemetry.estimated_dram_bytes_moved,
            got.telemetry.estimated_dram_bytes_moved
        );
    }
    assert_eq!(inputs.1.load(Ordering::Relaxed), 4 * rows);
}

// Count Rust allocations on the calling thread only. Other tests and
// concurrent worker startup must not affect this assertion.
mod allocations {
    use super::*;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct Counting;
    thread_local! {
        static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
    }
    fn record() {
        let _ = COUNT.try_with(|c| {
            if let Some(n) = c.get() {
                c.set(Some(n + 1));
            }
        });
    }
    #[global_allocator]
    static ALLOCATOR: Counting = Counting;
    // SAFETY: all pointers, sizes and layouts are forwarded to System unchanged.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record();
            System.alloc(layout)
        }
        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record();
            System.alloc_zeroed(layout)
        }
        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            record();
            System.realloc(ptr, layout, size)
        }
        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            System.dealloc(ptr, layout)
        }
    }

    #[test]
    fn warm_panels_and_tail_do_not_allocate() {
        let rows = 2 * panel::K * 64 + 39;
        let mut t = spec();
        for hot in [false, true] {
            if hot {
                // Wires 0 and 1 are zero and the live mask.
                t.onehot_chunks.push(spliff_core::OneHotChunkSpec {
                    base_wire: 0,
                    log_width: 1,
                });
            }
            for engine in [CpuEngine::scalar(), CpuEngine::new()] {
                let input = Inputs(rows, AtomicUsize::new(0));
                let s = Session::new(&t, rows as u64, &[8; 32], PrivacyMode::ZkConstantTime);
                let mut slot = Batch::buffer(s.stride * 32);
                let mut fold = Reduction::new(&s, 0, engine.name());
                engine.batch(&s, 0, &input, &mut slot);
                fold.push_single(&s, 0, &slot);
                COUNT.set(Some(0));
                for i in 1..s.count {
                    engine.batch(&s, i, &input, &mut slot);
                    fold.push_single(&s, i, &slot);
                }
                let n = COUNT.replace(None);
                assert_eq!(n, Some(0), "{} hot={hot}", engine.name());
                fold.finish(&s, 0.);
            }
        }
    }
}

#[test]
fn reused_planes_clear_padding_and_structural_zeros() {
    let mut scratch = trace::TraceScratch::default();
    for isa in isas() {
        // Switch between direct transposes, overlapping words, a padded
        // ring and a short last column. Fresh scalar storage is the oracle.
        for (width, n, dense) in [
            (128, 8192, true),
            (65, 515, false),
            (64, 65, true),
            (31, 33, false),
            (128, 1, false),
        ] {
            let mut t = spec();
            t.num_wires = width;
            if dense {
                t.forward_schedule
                    .extend((13..width).map(|dst| Not { dst, a: 0 }));
            }
            let input = Inputs(n, AtomicUsize::new(0));
            let s = Session::for_trace(&t, n as u64, PrivacyMode::ZkConstantTime);
            let p = s.panel(0);
            let (w, v) = trace::render(Isa::Scalar, &s, &p, &input);
            for cone in [true, false, true] {
                let (packed, virtuals) =
                    trace::render_into(isa, &s, &p, &input, cone, &mut scratch);
                assert_eq!(packed, &w[..]);
                assert_eq!(virtuals, if cone { &v[..] } else { &[] });
            }
        }
    }
}
