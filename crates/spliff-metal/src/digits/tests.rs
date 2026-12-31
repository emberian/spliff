use super::*;
use crate::standalone::FOLD_TAU as TAU;
use crate::MetalAmxEngine;
use spliff_core::{field::signed60, srel::SparseRow, PrivacyMode, Transcript, P60};
use spliff_prover::stage1::{TensorBin1, W0Matrix, BIN1_R, W0Z};
use spliff_prover::FusedTableEngine;
use spliff_verify::{
    pcs::{
        layers::{Linear, Shape},
        PcsKey,
    },
    range::{p2, p4},
};

const MODE: PrivacyMode = PrivacyMode::ZkStructuralZeroSkip;

fn source_row(i: usize, narrow: bool) -> [i32; 64] {
    let bias = if narrow { 16384 } else { 32768 };
    if i % 3 == 0 {
        return [0; 64];
    }
    std::array::from_fn(|k| match k {
        0 => -bias,
        1 => bias - 1,
        _ => ((i * 77777 + k * 3527) as i32 & (2 * bias - 1)) - bias,
    })
}

#[test]
fn resident_blocks_partials_and_fold() {
    let engine = MetalAmxEngine::try_new().unwrap();
    let key = PcsKey::universal();
    for width in [1024, 2048, 4096, 8192] {
        let narrow = matches!(width, 2048 | 8192);
        let source = DigitSource {
            rings: 3 * width / 8 + 3,
            narrow,
            read: &|i| {
                if i < width / 4 {
                    [0; 64]
                } else {
                    source_row(i, narrow)
                }
            },
        };
        assert!(matches!(
            engine.resident_digits(source, width, PrivacyMode::ZkConstantTime),
            Err(ProveError::Unsupported)
        ));
        let h = engine.resident_digits(source, width, MODE).unwrap();
        let mut digits = vec![[0; 64]; source.rings * 8];
        h.download(digits.as_flattened_mut()).unwrap();
        for (i, row) in digits.as_flattened().chunks_exact(512).enumerate() {
            for (x, d) in (source.read)(i).into_iter().zip(row.chunks_exact(8)) {
                let v = x + if narrow { 16384 } else { 32768 };
                for (j, &digit) in d.iter().enumerate() {
                    let expected =
                        ((v >> (2 * j)) & 3) as i8 - if narrow && j == 7 { 0 } else { 2 };
                    assert_eq!(digit, expected);
                }
            }
        }
        let images = h.blocks(key.freqs_for_width(width).0).unwrap();
        let (unique, map) = h.indexed_blocks(key.freqs_for_width(width).0).unwrap();
        assert_eq!(map.unwrap(), &[0, 0, 1, 2]);
        assert_eq!(unique.len(), 3);
        assert_eq!(unique[2], images[3]);
        let weights: Vec<_> = (0..width)
            .map(|r| E4([P60 - 1, r as u64, 1 << 31, P60 / 2 + r as u64]))
            .collect();
        let partials = h.partials(&weights).unwrap();
        let coins: Vec<[i8; 64]> = (0..4)
            .map(|j| std::array::from_fn(|k| ((j + k) % 5) as i8 - 2))
            .collect();
        let mut got = vec![[0; 64]; width];
        h.fold(&coins, &mut got).unwrap();
        let mut expected = vec![[0i64; 64]; width];
        for (j, block) in digits.chunks(width).enumerate() {
            assert_eq!(
                images[j].map(PcsKey::finish_frequency_dot),
                key.commit_block_radix4(block, false)
            );
            let mut sums = [E4::ZERO; 64];
            for (r, row) in block.iter().enumerate() {
                for (k, &v) in row.iter().enumerate() {
                    sums[k] =
                        sums[k].add(weights[r].scale((P60 as i64 + i64::from(v)) as u64 % P60));
                    for (l, &c) in coins[j].iter().enumerate() {
                        let sign = if l + k >= 64 { -1 } else { 1 };
                        expected[r][(l + k) % 64] += i64::from(v) * i64::from(c) * sign;
                    }
                }
            }
            assert_eq!(partials[j], sums);
        }
        assert!(got == expected);
        assert!(matches!(
            h.fold(&[[3; 64]; 4], &mut got),
            Err(ProveError::Layout)
        ));
        assert!(matches!(
            h.partials(&weights[..width - 1]),
            Err(ProveError::Layout)
        ));
    }
    let invalid = DigitSource {
        rings: 1,
        narrow: true,
        read: &|_| [16384; 64],
    };
    assert!(matches!(
        engine.resident_digits(invalid, 2048, MODE),
        Err(ProveError::InvalidRow)
    ));
}

#[test]
fn folded_response_overflow() {
    let engine = MetalAmxEngine::try_new().unwrap();
    let width = 1024;
    let source = DigitSource {
        rings: 129 * width / 8,
        narrow: false,
        read: &|_| [-32768; 64],
    };
    let h = engine.resident_digits(source, width, MODE).unwrap();
    let mut coins = vec![[-2; 64]; 129];
    // Deliberately offset the output to exercise the copy fallback.
    let mut buf = vec![[7; 64]; width + 1];
    assert!(matches!(
        h.fold(&coins, &mut buf[1..]),
        Err(ProveError::Response)
    ));
    coins[127..].fill([0; 64]);
    h.fold(&coins, &mut buf[1..]).unwrap();
    assert_eq!(buf[0], [7; 64]);
    for row in &buf[1..] {
        assert_eq!(*row, std::array::from_fn(|k| 127 * 4 * (2 * k as i64 - 62)));
    }
}

#[test]
fn radix4_tail_and_resident_range_grids_match_dense_e4() {
    let engine = MetalAmxEngine::try_new().unwrap();
    let mut tr = Transcript::cascade();
    let mut draw = || tr.draw_e4(b"grid");
    for narrow in [false, true] {
        let shape = Shape::new(189, narrow).unwrap();
        let physical = shape.size / 8;
        let rings = physical.next_power_of_two();
        let source = DigitSource {
            rings: physical,
            narrow,
            read: &|i| source_row(i, narrow),
        };
        let h = engine.resident_digits(source, 2048, MODE).unwrap();
        let linear = Linear {
            shape,
            point: &[],
            scale: draw(),
            target: E4::ZERO,
            pads: (shape.data..physical)
                .map(|_| std::array::from_fn(|_| draw()))
                .collect(),
        };
        let low = std::array::from_fn::<_, 64, _>(|_| draw());
        let high: Vec<_> = (0..shape.data).map(|_| draw()).collect();
        let tau_lo = std::array::from_fn::<_, 64, _>(|_| draw());
        let tau_hi: Vec<_> = (0..rings).map(|_| draw()).collect();
        let prepare = || {
            h.range(Radix4Weights {
                linear: &linear,
                low: &low,
                high: &high,
                tau_lo: &tau_lo,
                tau_hi: &tau_hi,
            })
            .unwrap()
        };
        let p = prepare();
        let table = std::array::from_fn(|_| draw());
        let factors = std::array::from_fn(|_| std::array::from_fn(|_| draw()));
        let mut quads = vec![[E4::ZERO; 2]; 512];
        let mut rows = Vec::new();
        let mut codes = vec![0; physical * 512];
        h.download(&mut codes).unwrap();
        let mut third = [E4::ZERO; 6];
        let fixed = [
            draw(),
            draw(),
            draw(),
            if narrow { draw() } else { E4::ZERO },
        ];
        let mix = |x: E4, y: E4, r: E4| x.add(y.sub(x).mul(r));
        let eval =
            |[l, w, e]: [E4; 3], a: E4, b: E4| l.mul(w).add(e.mul(a.mul(p4(w)).add(b.mul(p2(w)))));
        for (r, &tau) in tau_hi.iter().enumerate() {
            for k in 0..64 {
                let l = if r < shape.data {
                    high[r].mul(linear.scale).mul(low[k])
                } else if r < physical {
                    linear.pads[r - shape.data][k]
                } else {
                    E4::ZERO
                };
                let e = tau.mul(tau_lo[k]);
                let i = 8 * (64 * r + k);
                let digits = codes.get(i..i + 8).unwrap_or(&[0; 8]);
                let id = digits
                    .iter()
                    .rev()
                    .fold(0, |x, &d| x * 4 + (d + 2) as usize);
                for j in [id % 256, 256 + id / 256] {
                    quads[j][0] = quads[j][0].add(l);
                    quads[j][1] = quads[j][1].add(e);
                }
                let w = |x| mix(table[id % 256], table[id / 256], x);
                for (t, &[s, a, b]) in factors.iter().enumerate() {
                    third[t] =
                        third[t].add(eval([l.mul(s), w(E4::from_scalar(t as u64)), e], a, b));
                }
                rows.push([l.mul(fixed[1]), w(fixed[0]), e]);
            }
        }
        for (i, row) in quads.iter().enumerate() {
            assert_eq!(p.quads()[i], *row, "quad {i}");
        }
        let mut rounds = Vec::new();
        let got = p
            .tail(&table, &factors, &mut |grid| {
                if rounds.is_empty() {
                    assert_eq!(grid, third);
                    rounds.push((third, fixed));
                    return Some(fixed);
                }
                let x = draw();
                let mut expected = [E4::ZERO; 6];
                for i in 0..rows.len() / 2 {
                    let a = rows[2 * i];
                    let b = rows[2 * i + 1];
                    let at = |y| std::array::from_fn(|j| mix(a[j], b[j], y));
                    for (t, v) in expected.iter_mut().enumerate() {
                        *v = v.add(eval(at(E4::from_scalar(t as u64)), fixed[2], fixed[3]));
                    }
                    rows[i] = at(x);
                }
                assert_eq!(grid, expected, "rows={}", rows.len());
                rows.truncate(rows.len() / 2);
                let reply = [x, E4::ZERO, E4::ZERO, E4::ZERO];
                rounds.push((expected, reply));
                Some(reply)
            })
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(got, rows[0][1]);
        assert!(matches!(
            prepare().tail(&table, &factors, &mut |_| None),
            Err(ProveError::Sumcheck)
        ));
        let mut input = spliff_prover::stage1::Radix4Tail {
            digits: &codes,
            linear: &linear,
            low: &low,
            high: &high,
            tau_lo: &tau_lo,
            tau_hi: &tau_hi,
            table,
            factors,
        };
        let mut expected = rounds.into_iter();
        let streamed = engine
            .radix4_tail(&input, &mut |grid| {
                let (want, reply) = expected.next().unwrap();
                assert_eq!(grid, want);
                Some(reply)
            })
            .unwrap();
        assert!(expected.next().is_none());
        assert_eq!(streamed, rows[0][1]);
        assert!(matches!(
            engine.radix4_tail(&input, &mut |_| None),
            Err(ProveError::Sumcheck)
        ));
        input.digits = &codes[1..];
        assert!(matches!(
            engine.radix4_tail(&input, &mut |_| panic!("unexpected bind")),
            Err(ProveError::Unsupported)
        ));
        input.digits = &[2; 512];
        assert!(matches!(
            engine.radix4_tail(&input, &mut |_| panic!("unexpected bind")),
            Err(ProveError::InvalidRow)
        ));
    }
}

#[test]
fn compact_range_from_points_matches_dense_with_padding() {
    use spliff_verify::tensor_bin1::eq_e4;
    let engine = MetalAmxEngine::try_new().unwrap();
    let mut tr = Transcript::cascade();
    let mut draw = || tr.draw_e4(b"compact");
    // Exact powers of two have more tau variables than linear variables.
    // The last case crosses the first grid window with a partial second window.
    for (n, narrow) in [(1500, false), (2048, true), (50_000, true)] {
        let shape = Shape::new(n, narrow).unwrap();
        let physical = shape.size / 8;
        let source = DigitSource {
            rings: physical,
            narrow,
            read: &|i| source_row(i, narrow),
        };
        let h = engine.resident_digits(source, 2048, MODE).unwrap();
        let point: Vec<_> = (0..shape.data.next_power_of_two().ilog2() + 6)
            .map(|_| draw())
            .collect();
        let tau: Vec<_> = (0..physical.next_power_of_two().ilog2() + 6)
            .map(|_| draw())
            .collect();
        let linear = Linear::new(shape, &point, draw(), E4::ZERO);
        let low = eq_e4(&point[..6]);
        let tau_lo = eq_e4(&tau[..6]);
        let dense = h
            .range(Radix4Weights {
                linear: &linear,
                low: &low,
                tau_lo: &tau_lo,
                high: &eq_e4(&point[6..]),
                tau_hi: &eq_e4(&tau[6..]),
            })
            .unwrap();
        let compact = h
            .range_from_points(&linear, &low, &tau_lo, &tau[6..])
            .unwrap();
        assert_eq!(dense.quads(), compact.quads());
        let table = std::array::from_fn(|_| draw());
        let factors = std::array::from_fn(|_| std::array::from_fn(|_| draw()));
        let mut rounds = vec![];
        let end = dense
            .tail(&table, &factors, &mut |grid| {
                let reply = std::array::from_fn(|_| draw());
                rounds.push((grid, reply));
                Some(reply)
            })
            .unwrap();
        let mut rounds = rounds.into_iter();
        let got = compact
            .tail(&table, &factors, &mut |grid| {
                let (expected, reply) = rounds.next().unwrap();
                assert_eq!(grid, expected);
                Some(reply)
            })
            .unwrap();
        assert!(rounds.next().is_none());
        assert_eq!(got, end);
        assert!(matches!(
            h.range_from_points(&linear, &low, &tau_lo, &[E4::ONE; 26]),
            Err(ProveError::Unsupported)
        ));
    }
}

#[test]
#[ignore = "large Metal range timing"]
fn large_range() {
    use spliff_verify::tensor_bin1::eq_e4;
    let engine = MetalAmxEngine::try_new().unwrap();
    let mut tr = Transcript::cascade();
    let mut draw = || tr.draw_e4(b"timing");
    let shape = Shape::new(1 << 20, true).unwrap();
    let point: Vec<_> = (0..26).map(|_| draw()).collect();
    let tau: Vec<_> = (0..27).map(|_| draw()).collect();
    let linear = Linear::new(shape, &point, draw(), draw());
    let source = DigitSource {
        rings: shape.size / 8,
        narrow: true,
        read: &|i| source_row(i, true),
    };
    let h = engine.resident_digits(source, 8192, MODE).unwrap();
    let weights = Radix4Weights {
        linear: &linear,
        low: &eq_e4(&point[..6]),
        high: &eq_e4(&point[6..]),
        tau_lo: &eq_e4(&tau[..6]),
        tau_hi: &eq_e4(&tau[6..]),
    };
    let range = h.range(weights).unwrap();
    let table = std::array::from_fn(|_| draw());
    let factors = std::array::from_fn(|_| std::array::from_fn(|_| draw()));
    let mut count = 0;
    let _ = range
        .tail(&table, &factors, &mut |_| {
            count += 1;
            Some(std::array::from_fn(|_| draw()))
        })
        .unwrap();
    assert_eq!(count, shape.rounds() - 2);
}

// Use a dense polynomial as the oracle, including explicit padding.
// A different round order changes messages even if the claim agrees.
fn check_rounds(mut pairs: Vec<[E4; 2]>, run: impl FnOnce(&mut W0Bind<'_>) -> Proof<[E4; 2]>) {
    let mut tr = Transcript::cascade();
    pairs.resize(pairs.len().next_power_of_two(), [E4::ZERO; 2]);
    let result = run(&mut |actual| {
        assert!(pairs.len() >= 2);
        let grid = [0, 2].map(|t| {
            pairs
                .par_chunks_exact(2)
                .with_min_len(4096)
                .map(|p| {
                    let [a, b] = [0, 1].map(|i| p[0][i].add(p[1][i].sub(p[0][i]).scale(t)));
                    a.mul(b)
                })
                .reduce(|| E4::ZERO, E4::add)
        });
        assert_eq!(actual, grid);
        let x = tr.draw_e4(b"test");
        pairs = pairs
            .par_chunks_exact(2)
            .with_min_len(4096)
            .map(|p| [0, 1].map(|i| p[0][i].add(p[1][i].sub(p[0][i]).mul(x))))
            .collect();
        Some(x)
    })
    .unwrap();
    assert_eq!(pairs, [result]);
}

// Expand the full coefficient matrix, including all unweighted rings.
// This oracle has no batching, scatter, or tensor-axis fusion.
fn check_linear(d: &dyn DigitsHandle, input: &W0Linear<'_>, read: &dyn Fn(usize) -> [i32; 64]) {
    let (z, j) = (input.z, input.j);
    let (l1, l2, l3) = (j.l1, j.l2, j.l3);
    let mut pairs = vec![[E4::ZERO; 2]; input.rings.next_power_of_two() * 64];
    for (r, dst) in pairs.chunks_exact_mut(64).take(input.rings).enumerate() {
        for (p, x) in dst.iter_mut().zip(read(r)) {
            p[1] = E4::from_scalar(signed60(i128::from(x)));
        }
    }
    for m in &input.matrices {
        for &(i, w) in &m.blocks {
            for (p, &b) in pairs[i * 64..].iter_mut().zip(m.base.as_flattened()) {
                p[0] = p[0].add(b.mul(w));
            }
        }
    }
    for r in 0..z.plane {
        for c in 0..64 {
            let mut sum = E4::ZERO;
            for (k, e) in input.eta.iter().enumerate() {
                let i = (k << (l1 + l2 + l3)) + 64 * r + c;
                let sign = j.s1[i >> (l2 + l3)]
                    * j.s2[(k << l2) + (i >> l3) % (1 << l2)]
                    * j.b3[(k << l3) + i % (1 << l3)];
                sum = sum.add(e.scale(signed60(sign as i128)));
            }
            for (t, &w) in input.beta.iter().enumerate() {
                let p = &mut pairs[(z.start + z.plane * t + r) * 64 + c];
                p[0] = p[0].add(sum.mul(w));
            }
        }
    }
    check_rounds(pairs, |bind| d.linear(input, bind));
}

#[test]
fn resident_rounds_match_dense() {
    let engine = MetalAmxEngine::try_new().unwrap();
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
    check_rounds(pairs, |bind| d.gram(&gram, bind));
    assert!(matches!(
        d.gram(&gram, &mut |_| None),
        Err(ProveError::Sumcheck)
    ));
    let malformed = W0Gram { panels: 5, ..gram };
    assert!(matches!(
        d.gram(&malformed, &mut |_| panic!("bound an invalid panel")),
        Err(ProveError::Unsupported)
    ));

    let signs = |n| (0..n).map(|i| ((i * 37 + i / 3) % 3) as i8 - 1).collect();
    let eta = std::array::from_fn(|_| f());
    let base = std::array::from_fn::<_, 3, _>(|_| std::array::from_fn(|_| f()));
    // Test the native 64-wire split, multiple inner rings, and both
    // ways small tables can split a sign axis across coefficients.
    for (l1, l2, l3) in [(1, 1, 6), (1, 0, 7), (1, 2, 5), (3, 3, 2)] {
        let j = TensorBin1 {
            l1,
            l2,
            l3,
            s1: signs(BIN1_R << l1),
            s2: signs(BIN1_R << l2),
            b3: signs(BIN1_R << l3),
        };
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
        let mut input = W0Linear {
            rings,
            matrices,
            z,
            j: &j,
            eta: &eta,
            beta: &lambda,
        };
        check_linear(&*d, &input, &read);
        if l3 == 6 {
            assert!(matches!(
                d.linear(&input, &mut |_| None),
                Err(ProveError::Sumcheck)
            ));
            input.matrices[0].blocks[1].0 = 2;
            assert!(matches!(
                d.linear(&input, &mut |_| panic!("bound overlapping blocks")),
                Err(ProveError::Unsupported)
            ));
        }
    }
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
fn retained_w0_matches_checked_upload() {
    use spliff_core::{
        srel::{HotwireLinkSpec, Port, WireLink},
        SrelBundle, TableSpec,
    };
    use spliff_prover::{
        stage1::{FoldedLayout, W0Source},
        TableInputStream,
    };
    use spliff_verify::{
        b4_folded,
        pcs::{layers::Layer, PCS_BLOCK},
    };

    struct Blank(u64);
    impl TableInputStream for Blank {
        fn total_rows(&self) -> u64 {
            self.0
        }
        fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {}
    }

    let engine = MetalAmxEngine::try_new().unwrap();
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../srel/sha256.srel");
    let sha = SrelBundle::decode(&std::fs::read(path).unwrap()).unwrap();
    let table = |width| TableSpec {
        name: format!("linked_{width}"),
        num_wires: width,
        public_ties: 0,
        num_hints: 0,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: vec![],
    };
    let linked = SrelBundle {
        name: "linked".into(),
        tables: vec![table(69), table(4)],
        hotwire: Some(HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: vec![WireLink::Copy(Port(0, 0, 2), Port(1, 0, 2), 1)],
        }),
        shout_roms: vec![],
        twist_memories: vec![],
    };
    for (s, counts) in [(&sha, vec![1024]), (&linked, vec![64, 32])] {
        let public: usize = s
            .tables
            .iter()
            .zip(&counts)
            .map(|(t, n)| t.public_ties as usize * n)
            .sum();
        let mut stmt = vec![0; public.div_ceil(8)];
        crate::standalone::bind_public_rows(&mut stmt, s, &counts);
        let (l, shapes) = b4_folded::bundle_layout(s, counts.clone(), &stmt, false).unwrap();
        let fl = FoldedLayout::with_shapes(s, &l, Some(&shapes), 0).unwrap();
        let shape = Shape::new(fl.w0_total, true).unwrap();
        let width = Layer::new(shape).unwrap().r_blk;
        let c = fl.w0_c_levels[0].0.offset;
        let z = fl.w0_z_levels[0].0.offset;
        let yg = fl.w0_ygz_levels[0].0.offset;
        let occupied = |i: usize| {
            fl.w0_c_levels
                .iter()
                .chain(&fl.w0_ygz_levels)
                .chain(&fl.w0_z_levels)
                .any(|(seg, n, _, _)| i.wrapping_sub(seg.offset) < *n)
                || [fl.w0_c_ulo, fl.w0_ygz_ulo, fl.w0_z_ulo]
                    .iter()
                    .any(|seg| i.wrapping_sub(seg.offset) < seg.len)
                || i >= fl.w0_total
        };
        let read = |i: usize| {
            if !occupied(i) || (i / 1024) % 7 == 1 {
                [0; 64]
            } else {
                source_row(i, true)
            }
        };
        let source = DigitSource {
            rings: shape.size / 8,
            narrow: true,
            read: &read,
        };
        let rows: Vec<_> = counts.iter().map(|&n| Blank(n as u64)).collect();
        let streams: Vec<_> = rows.iter().map(|r| r as &dyn TableInputStream).collect();
        let cache_yg = counts.len() == 1;
        let from_cache = |invalid: bool| {
            let mut state = engine
                .resident_b4_fold(s, &fl, &streams, &stmt, MODE)
                .unwrap();
            assert!(state.supports_b4_w0());
            let key = PcsKey::universal().prepared_freqs();
            for (first, len) in [(c, fl.c_total), (yg, fl.ygz_total), (z, fl.z_total)] {
                if first == c {
                    state.retain_w0(W0Source::C);
                } else if first == z {
                    state.retain_w0(W0Source::Z);
                } else if cache_yg {
                    state.retain_b4_yg();
                } else {
                    continue;
                }
                let mut batch = source.gather(&[(first, len)]).unwrap();
                batch.resize(len.next_multiple_of(PCS_BLOCK), [0; 64]);
                if invalid && first == z {
                    batch[len - 1][63] = 16384;
                }
                // Exercise the second stripe's nonzero offset in pm60_forward.
                for (i, stripe) in batch.chunks(8 * PCS_BLOCK).enumerate() {
                    let spectra = state.tree_batch((i == 0).then_some(key), stripe).unwrap();
                    assert_eq!(spectra.len(), stripe.len() / PCS_BLOCK);
                    if i == 1 && first == c {
                        let reference =
                            pm60::tree(&engine.device.job(MODE), &mut None, Some(key), stripe)
                                .unwrap();
                        assert!(spectra == reference);
                    }
                }
                batch.fill([0; 64]);
            }
            let check = |i: usize| {
                assert!(occupied(i), "alignment gap at {i}");
                assert!(i.wrapping_sub(c) >= fl.c_total && i.wrapping_sub(z) >= fl.z_total);
                assert!(!cache_yg || i.wrapping_sub(yg) >= fl.ygz_total);
                read(i)
            };
            state.finish_w0().unwrap().encode(
                DigitSource {
                    read: &check,
                    ..source
                },
                width,
                &fl,
            )
        };
        let mut expected = vec![0; shape.size * 64];
        let reference = engine.resident_digits(source, width, MODE).unwrap();
        reference.download(&mut expected).unwrap();
        let mut actual = vec![0; expected.len()];
        let handle = from_cache(false).unwrap();
        handle.download(&mut actual).unwrap();
        assert!(actual == expected);
        // Check both the zero-block map and the spectra it indexes.
        if !cache_yg {
            let key = PcsKey::universal().freqs_for_width(width).0;
            let (images, map) = handle.indexed_blocks(key).unwrap();
            let (expected, ids) = reference.indexed_blocks(key).unwrap();
            assert_eq!(map, ids);
            assert!(images == expected);
        }
        // Compare the signed planes independently of both Metal paths.
        assert!(actual.par_chunks_exact(512).enumerate().all(|(i, row)| {
            read(i).into_iter().zip(row.chunks_exact(8)).all(|(x, d)| {
                d.iter().enumerate().all(|(k, &v)| {
                    v == (((x + 16384) >> (2 * k)) & 3) as i8 - if k == 7 { 0 } else { 2 }
                })
            })
        }));
        if !cache_yg {
            // Address each table independently in the same retained W0.
            // These direct handle calls do not depend on prover routing.
            let mut tr = Transcript::cascade();
            let mut draw = || tr.draw_e4(b"linked");
            let lambda = std::array::from_fn(|_| draw());
            let mu = std::array::from_fn(|_| draw());
            let diag = draw();
            for (t, spec) in s.tables.iter().enumerate() {
                let panel = fl.w_pad_rings[t];
                let layout = W0Z {
                    start: z + fl.z_segs[t].offset,
                    panel,
                    plane: fl.p_pad[t] * panel,
                };
                let rows = spec.num_wires as usize;
                let gram = W0Gram {
                    z: layout,
                    panels: fl.p_cnt[t],
                    rows,
                    spec,
                    lambda: &lambda,
                    mu: &mu,
                    diag,
                };
                let mut pairs = Vec::new();
                for p in 0..gram.panels {
                    for v in 0..rows {
                        let mut pair = [E4::ZERO, E4::ZERO.sub(diag)];
                        for j in 0..TAU {
                            let x =
                                read(layout.start + j * layout.plane + p * panel + v / 64)[v % 64];
                            for (y, w) in pair.iter_mut().zip([lambda[j], mu[j]]) {
                                *y = y.add(w.scale(signed60(x as i128)));
                            }
                        }
                        pairs.push(pair);
                    }
                    pairs.resize((p + 1) * rows.next_power_of_two(), [E4::ZERO; 2]);
                }
                check_rounds(pairs, |bind| handle.gram(&gram, bind));
            }
            // The public ABI carries one tensor projection. Give it the
            // second Z segment and span both tables with matrix terms.
            let panel = fl.w_pad_rings[1];
            let layout = W0Z {
                start: z + fl.z_segs[1].offset,
                panel,
                plane: fl.p_pad[1] * panel,
            };
            let basis = [std::array::from_fn(|_| draw())];
            let eta = std::array::from_fn(|_| draw());
            let mut blocks = fl
                .c_segs
                .iter()
                .map(|seg| (c + seg.offset, draw()))
                .chain(fl.z_segs.iter().map(|seg| (z + seg.offset, E4::ONE)))
                .collect::<Vec<_>>();
            blocks.sort_by_key(|b| b.0);
            let j = TensorBin1::new(&mut tr, layout.plane.ilog2() as usize + 6).unwrap();
            let input = W0Linear {
                rings: fl.w0_total,
                matrices: vec![W0Matrix {
                    base: &basis,
                    blocks,
                }],
                z: layout,
                j: &j,
                eta: &eta,
                beta: &lambda,
            };
            check_linear(&*handle, &input, &read);
            assert!(matches!(from_cache(true), Err(ProveError::InvalidRow)));
        }
    }
}
