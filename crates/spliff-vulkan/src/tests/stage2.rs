use super::*;
use crate::resident::Proof;
use spliff_core::{field::signed60, Transcript, E4};
use spliff_prover::{
    stage1::{
        DigitSource, DigitsHandle, FoldedLayout, TensorBin1, W0Bind, W0Gram, W0Linear, W0Matrix,
        W0Source, BIN1_R, W0Z,
    },
    ProveError,
};
use spliff_verify::links::fold::TAU;

// Use a dense polynomial as the oracle, including explicit padding.
// A different round order changes messages even if the claim agrees.
fn check(mut pairs: Vec<[E4; 2]>, run: impl FnOnce(&mut W0Bind<'_>) -> Proof<[E4; 2]>) {
    let mut tr = Transcript::cascade();
    pairs.resize(pairs.len().next_power_of_two(), [E4::ZERO; 2]);
    let result = run(&mut |actual| {
        assert!(pairs.len() >= 2);
        let grid = [0, 2].map(|t| {
            pairs.chunks_exact(2).fold(E4::ZERO, |sum, p| {
                let [a, b] = [0, 1].map(|i| p[0][i].add(p[1][i].sub(p[0][i]).scale(t)));
                sum.add(a.mul(b))
            })
        });
        assert_eq!(actual, grid, "round with {} rows", pairs.len());
        let x = tr.draw_e4(b"test");
        pairs = pairs
            .chunks_exact(2)
            .map(|p| [0, 1].map(|i| p[0][i].add(p[1][i].sub(p[0][i]).mul(x))))
            .collect();
        Some(x)
    })
    .unwrap();
    assert_eq!(pairs, [result]);
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn resident_rounds_match_dense() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    eprintln!("Stage 2 device {:?}", engine.device_name());
    let mode = PrivacyMode::ZkStructuralZeroSkip;
    let rings = 79;
    let read = |i: usize| {
        std::array::from_fn(|k| match k {
            0 => -16384,
            1 => 16383,
            2 => 0,
            _ => ((i * 1391 + k * 1237) % 32768) as i32 - 16384,
        })
    };
    let d = engine
        .resident_digits(
            DigitSource {
                rings,
                narrow: true,
                read: &read,
            },
            2048,
            mode,
        )
        .unwrap();
    let z = W0Z {
        start: 3,
        panel: 1,
        plane: 4,
    };
    let spec = spliff_core::TableSpec {
        name: "test".into(),
        num_wires: 4,
        public_ties: 0,
        num_hints: 0,
        onehot_chunks: vec![],
        forward_schedule: vec![],
        constraints: vec![
            SparseRow::affine_bit(vec![(1, 1), (3, -8)]),
            SparseRow::product(vec![(0, 1)], 1, 2),
        ],
    };
    let mut tr = Transcript::cascade();
    let mut f = || tr.draw_e4(b"test");
    let lambda = std::array::from_fn(|_| f());
    let mu = std::array::from_fn(|_| f());
    let diag = f();
    let gram = W0Gram {
        z,
        panels: 3,
        rows: 7,
        spec: &spec,
        lambda: &lambda,
        mu: &mu,
        diag,
    };
    let mut pairs = Vec::new();
    for p in 0..3 {
        for v in 0..7 {
            let mut pair = [E4::ZERO, E4::ZERO.sub(diag)];
            for j in 0..TAU {
                let r = read(z.start + j * z.plane + p);
                let x = match v {
                    4 => r[1] - 8 * r[3],
                    5 => r[0],
                    6 => r[1] + r[2] - 2 * r[0],
                    _ => r[v],
                };
                for (y, w) in pair.iter_mut().zip([lambda[j], mu[j]]) {
                    *y = y.add(w.scale(signed60(x as i128)));
                }
            }
            pairs.push(pair);
        }
        pairs.push([E4::ZERO; 2]);
    }
    check(pairs, |bind| d.gram(&gram, bind));

    let signs = |n| (0..n).map(|i| ((i * 37 + i / 3) % 3) as i8 - 1).collect();
    let j = TensorBin1 {
        l1: 1,
        l2: 1,
        l3: 6,
        s1: signs(2 * BIN1_R),
        s2: signs(2 * BIN1_R),
        b3: signs(64 * BIN1_R),
    };
    let eta = std::array::from_fn(|_| f());
    let base = std::array::from_fn::<_, 3, _>(|_| std::array::from_fn(|_| f()));
    let matrices = vec![
        W0Matrix {
            base: &base,
            blocks: vec![(0, f()), (5, f()), (76, f())],
        },
        W0Matrix {
            base: &base[..1],
            blocks: (5..40).map(|i| (i, f())).collect(),
        },
    ];
    let input = W0Linear {
        rings,
        matrices,
        z,
        j: &j,
        eta: &eta,
        beta: &lambda,
    };
    check_linear(&*d, &input, &read);
    let mut unsupported = input;
    unsupported.matrices[0].blocks[1].0 = 2;
    assert!(matches!(
        d.linear(&unsupported, &mut |_| panic!(
            "advanced transcript on overlapping blocks"
        )),
        Err(ProveError::Unsupported)
    ));
    assert!(matches!(
        d.gram(&gram, &mut |_| None),
        Err(ProveError::Sumcheck)
    ));
    assert!(matches!(
        d.gram(&W0Gram { rows: 8, ..gram }, &mut |_| panic!(
            "advanced transcript on bad shape"
        )),
        Err(ProveError::Unsupported)
    ));
    assert!(matches!(
        engine.resident_digits(
            DigitSource {
                rings,
                narrow: true,
                read: &|_| panic!("read in constant-time mode")
            },
            2048,
            PrivacyMode::ZkConstantTime
        ),
        Err(ProveError::Unsupported)
    ));
    let v = std::array::from_fn(|_| f());
    let out = d.b4_adjoint(&[v], &base[0]).unwrap();
    for i in 0..256 {
        let mut sum = E4::ZERO;
        for k in 0..64 {
            let s = (i + k) / 64;
            let term = v[(s % 4) * 64 + k].mul(base[0][(i + k) % 64]);
            sum = if s == 4 { sum.sub(term) } else { sum.add(term) };
        }
        assert_eq!(out[0][i], sum);
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn retained_w0_matches_checked_upload() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    for tables in [1, 2] {
        check_retained(&engine, tables);
    }
}

fn check_retained(engine: &VulkanRdnaEngine, tables: usize) {
    use super::standalone::{instance, statement, Inputs};
    use spliff_verify::{
        b4_folded,
        pcs::{
            layers::{Layer, Shape},
            PcsKey, PCS_BLOCK,
        },
    };
    let mode = PrivacyMode::ZkStructuralZeroSkip;
    // Make all three single-table trees large enough to take the
    // full-width device path, without requiring an application fixture.
    let n = 512;
    let (mut bundle, _) = instance(n);
    if tables == 2 {
        bundle.tables.push(bundle.tables[0].clone());
    }
    let wide = &mut bundle.tables[0];
    wide.num_wires = 16385;
    wide.forward_schedule
        .extend((65..wide.num_wires).map(|dst| Not { dst, a: 0 }));
    let rows = vec![n; tables];
    let stmt = statement(&bundle, &rows);
    let (l, b4) = b4_folded::bundle_layout(&bundle, rows, &stmt, false).unwrap();
    let fl = FoldedLayout::with_shapes(&bundle, &l, Some(&b4), 0).unwrap();
    if tables == 1 {
        for levels in [&fl.w0_c_levels, &fl.w0_ygz_levels, &fl.w0_z_levels] {
            assert_eq!(levels[0].2, PCS_BLOCK);
        }
    }
    let stream = Inputs(n);
    let streams = vec![&stream as &dyn TableInputStream; tables];
    let shape = Shape::new(fl.w0_total, true).unwrap();
    let width = Layer::new(shape).unwrap().r_blk;
    let c = fl.w0_c_levels[0].0.offset;
    let z = fl.w0_z_levels[0].0.offset;
    let yg = fl.w0_ygz_levels[0].0.offset;
    let live = |i: usize| {
        fl.w0_c_levels
            .iter()
            .chain(&fl.w0_ygz_levels)
            .chain(&fl.w0_z_levels)
            .any(|(seg, n, _, _)| i.wrapping_sub(seg.offset) < *n)
            || [fl.w0_c_ulo, fl.w0_ygz_ulo, fl.w0_z_ulo]
                .iter()
                .any(|s| i.wrapping_sub(s.offset) < s.len)
            || i >= fl.w0_total
    };
    let read = |i: usize| {
        if !live(i) || i.wrapping_sub(c) < width / 4 {
            [0; 64]
        } else {
            std::array::from_fn(|k| ((i * 37 + k * 79) % 32768) as i32 - 16384)
        }
    };
    let source = DigitSource {
        rings: shape.size / 8,
        narrow: true,
        read: &read,
    };
    let key = PcsKey::universal();
    let from_cache = |invalid: bool, retain_yg: bool| {
        let mut state = engine
            .resident_b4_fold(&bundle, &fl, &streams, &stmt, mode)
            .unwrap();
        assert!(state.supports_b4_w0());
        for (start, len, src) in [
            (c, fl.c_total, Some(W0Source::C)),
            (yg, fl.ygz_total, None),
            (z, fl.z_total, Some(W0Source::Z)),
        ] {
            if let Some(src) = src {
                state.retain_w0(src);
            } else if retain_yg {
                state.retain_b4_yg();
            } else {
                continue;
            }
            let rows = source.gather(&[(start, len)]).unwrap();
            let mut digits = vec![[0i16; 64]; len.next_multiple_of(PCS_BLOCK)];
            digits[..len].copy_from_slice(&rows);
            if invalid && start == c {
                digits[0][63] = 16384;
            }
            for (page, stripe) in digits.chunks(4 * PCS_BLOCK).enumerate() {
                state
                    .tree_batch((page == 0).then(|| key.prepared_freqs()), stripe)
                    .unwrap();
            }
        }
        let checked = |i: usize| {
            assert!(live(i), "reader visited an alignment gap");
            assert!(i.wrapping_sub(c) >= fl.c_total && i.wrapping_sub(z) >= fl.z_total);
            assert!(!retain_yg || i.wrapping_sub(yg) >= fl.ygz_total);
            read(i)
        };
        state.finish_w0().unwrap().encode(
            DigitSource {
                read: &checked,
                ..source
            },
            width,
            &fl,
        )
    };
    let reference = engine.resident_digits(source, width, mode).unwrap();
    let mut expected = vec![0; shape.size * 64];
    reference.download(&mut expected).unwrap();
    // Check the codec independently of both GPU paths, including
    // every zero gap, fresh pad and unsigned top digit.
    for (i, ring) in expected.chunks_exact(512).enumerate() {
        for (x, digits) in read(i).into_iter().zip(ring.chunks_exact(8)) {
            let code: [i8; 8] = std::array::from_fn(|k| {
                let raw = ((x + 16384) >> (2 * k)) & 3;
                if k == 7 {
                    raw as i8
                } else {
                    raw as i8 - 2
                }
            });
            assert_eq!(digits, code, "ring {i}");
        }
    }
    let weights: Vec<_> = (0..width)
        .map(|i| E4::from_scalar((i + 1) as u64))
        .collect();
    let partials = reference.partials(&weights).unwrap();
    for retain_yg in [true, false] {
        let cached = from_cache(false, retain_yg).unwrap();
        let mut actual = vec![0; expected.len()];
        cached.download(&mut actual).unwrap();
        assert!(actual == expected);
        // A wrong liveness bit can merge a nonzero block into the
        // shared zero slot even when its downloaded bytes are correct.
        assert!(cached.partials(&weights).unwrap() == partials);
    }
    assert!(matches!(
        from_cache(true, true),
        Err(ProveError::InvalidRow)
    ));
}

fn check_linear(d: &dyn DigitsHandle, input: &W0Linear<'_>, read: &dyn Fn(usize) -> [i32; 64]) {
    let mut pairs = vec![[E4::ZERO; 2]; input.rings * 64];
    for (i, ring) in pairs.chunks_exact_mut(64).enumerate() {
        for (pair, x) in ring.iter_mut().zip(read(i)) {
            pair[1] = E4::from_scalar(signed60(x as i128));
        }
    }
    for m in &input.matrices {
        for &(i, w) in &m.blocks {
            for (p, &b) in pairs[i * 64..].iter_mut().zip(m.base.as_flattened()) {
                p[0] = p[0].add(b.mul(w));
            }
        }
    }
    let j = input.j;
    let z = input.z;
    for i in 0..z.plane * 64 {
        let mut sum = E4::ZERO;
        for (k, e) in input.eta.iter().enumerate() {
            let sign = j.s1[(k << j.l1) + (i >> (j.l2 + j.l3))]
                * j.s2[(k << j.l2) + ((i >> j.l3) % (1 << j.l2))]
                * j.b3[(k << j.l3) + (i % (1 << j.l3))];
            sum = sum.add(e.scale(signed60(sign as i128)));
        }
        for (t, &w) in input.beta.iter().enumerate() {
            let p = &mut pairs[(z.start + z.plane * t) * 64 + i];
            p[0] = p[0].add(sum.mul(w));
        }
    }
    check(pairs, |bind| d.linear(input, bind));
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn sharded_table_offsets_match_dense() {
    use super::standalone::{instance, statement};
    use spliff_verify::{b4_folded, links::fold::visit_v};
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let (mut s, _) = instance(128);
    // Remove the deliberately non-power-of-two test coefficient.
    s.tables[0].constraints.pop();
    s.tables.push(s.tables[0].clone());
    s.tables[1].num_wires = 130;
    let rows = vec![128, 64];
    let stmt = statement(&s, &rows);
    let (l, shapes) = b4_folded::bundle_layout(&s, rows, &stmt, false).unwrap();
    let fl = FoldedLayout::with_shapes(&s, &l, Some(&shapes), 0).unwrap();
    // Keep the bundle's relative Z offsets. Start near the end of a
    // small shard to force a boundary inside the first plane sequence.
    let origin = fl.z_segs.iter().map(|seg| seg.offset).min().unwrap();
    let starts = fl
        .z_segs
        .iter()
        .map(|seg| 119 + seg.offset - origin)
        .collect::<Vec<_>>();
    let rings = fl
        .z_segs
        .iter()
        .zip(&starts)
        .map(|(seg, start)| start + seg.len)
        .max()
        .unwrap()
        + 5;
    let read = |i: usize| {
        if i % 7 == 0 {
            [0; 64]
        } else {
            std::array::from_fn(|k| ((i * 1931 + k * 337) % 32768) as i32 - 16384)
        }
    };
    let d = crate::digits::upload_sharded(
        &engine,
        DigitSource {
            rings,
            narrow: true,
            read: &read,
        },
        1024,
        128,
    )
    .unwrap();
    let mut tr = Transcript::cascade();
    let mut f = || tr.draw_e4(b"test");
    let lambda = std::array::from_fn(|_| f());
    let mu = std::array::from_fn(|_| f());
    let eta = std::array::from_fn(|_| f());
    let base = std::array::from_fn::<_, 4, _>(|_| std::array::from_fn(|_| f()));
    for (t, spec) in s.tables.iter().enumerate() {
        let z = W0Z {
            start: starts[t],
            panel: fl.w_pad_rings[t],
            plane: fl.p_pad[t] * fl.w_pad_rings[t],
        };
        let gram = W0Gram {
            z,
            panels: fl.p_cnt[t],
            rows: fl.v_cnt[t],
            spec,
            lambda: &lambda,
            mu: &mu,
            diag: f(),
        };
        let mut pairs = Vec::new();
        for p in 0..gram.panels {
            let mut panel = vec![[E4::ZERO, E4::ZERO.sub(gram.diag)]; gram.rows];
            for j in 0..TAU {
                let mut iter = panel.iter_mut();
                visit_v(
                    spec,
                    false,
                    |i| i64::from(read(z.start + j * z.plane + p * z.panel + i / 64)[i % 64]),
                    |x| {
                        let pair = iter.next().unwrap();
                        for (v, w) in pair.iter_mut().zip([lambda[j], mu[j]]) {
                            *v = v.add(w.scale(signed60(x as i128)));
                        }
                    },
                )
                .unwrap();
                assert!(iter.next().is_none());
            }
            panel.resize(gram.rows.next_power_of_two(), [E4::ZERO; 2]);
            pairs.extend(panel);
        }
        check(pairs, |bind| d.gram(&gram, bind));
        let signs = |n| (0..n).map(|i| ((i * 37 + i / 7) % 3) as i8 - 1).collect();
        let l3 = 6 + z.plane.ilog2() as usize;
        let j = TensorBin1 {
            l1: 0,
            l2: 0,
            l3,
            s1: signs(BIN1_R),
            s2: signs(BIN1_R),
            b3: signs(BIN1_R << l3),
        };
        let mut blocks = vec![(126, f()), (starts[0] + 17, f()), (starts[1] + 17, f())];
        blocks.sort_unstable_by_key(|v| v.0);
        let input = W0Linear {
            rings,
            matrices: vec![W0Matrix {
                base: &base,
                blocks,
            }],
            z,
            j: &j,
            eta: &eta,
            beta: &lambda,
        };
        check_linear(&*d, &input, &read);
    }
}
