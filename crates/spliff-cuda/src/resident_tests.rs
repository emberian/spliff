use super::*;
use spliff_core::{E4, P60};
use spliff_prover::FusedTableEngine;

const FIXTURES: [&[u8]; 4] = [
    include_bytes!("../../../srel/sha256.srel"),
    include_bytes!("../../../srel/blake3.srel"),
    include_bytes!("../../../srel/simon128.srel"),
    include_bytes!("../../../srel/keccak.srel"),
];

#[test]
fn pinned_layouts_and_rejection() {
    for bytes in FIXTURES {
        let mut bundle = SrelBundle::decode(bytes).unwrap();
        assert_eq!(bundle.encode(), bytes);
        let fast = Plan::compiled(&bundle, 128).unwrap();
        let generic = Plan::build(&bundle.tables[0], 1, 128, Work::Resident).unwrap();
        assert_eq!(
            (fast.words, fast.vwords, fast.pairs),
            (generic.words, generic.vwords, generic.pairs)
        );
        bundle.tables[0].forward_schedule.swap(0, 1);
        assert!(Plan::compiled(&bundle, 128).is_none());
        bundle.tables[0].forward_schedule.swap(0, 1);
        bundle.tables[0].public_ties -= 1;
        assert!(Plan::compiled(&bundle, 128).is_none());
    }
}

#[test]
#[ignore = "requires CUDA and compiled PTX"]
fn fused_tree_matches_cpu_dots_and_upload_sizes() {
    use spliff_core::field::{add60, mul60, ntt16, slots60};

    let gpu = CudaAmpereEngine::try_new().unwrap();
    let mut rng = blake3::Hasher::new().finalize_xof();
    let mut key = vec![[0u64; 128]; S1_RANK * 2048];
    for row in &mut key {
        let mut bytes = [0; 1024];
        rng.fill(&mut bytes);
        let (words, _) = bytes.as_chunks::<8>();
        *row = std::array::from_fn(|i| u64::from_le_bytes(words[i]) % P60);
    }
    // A full split of near-maximum products exercises the high carry.
    key[..TREE_COLUMNS].fill([P60 - 1; 128]);
    let mut short = vec![[0i16; 64]; 2048];
    for row in &mut short[..TREE_COLUMNS] {
        row[0] = -1;
    }
    for row in &mut short[TREE_COLUMNS..2048 - 1] {
        let mut bytes = [0; 128];
        rng.fill(&mut bytes);
        *row = std::array::from_fn(|i| i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
    }
    short[TREE_COLUMNS][..2].copy_from_slice(&[i16::MIN, i16::MAX]);
    let reference = |rows: &[[i16; 64]]| {
        let mut sum = [[0; 128]; S1_RANK];
        for (j, row) in rows.iter().enumerate() {
            let freq = ntt16::forward(&slots60(&row.map(i64::from)));
            for (k, dst) in sum.iter_mut().enumerate() {
                for (i, x) in dst.iter_mut().enumerate() {
                    *x = add60(*x, mul60(freq[i], key[k * 2048 + j][i]));
                }
            }
        }
        sum
    };
    let expected = reference(&short);
    let compact: Vec<_> = short[..1999]
        .iter()
        .map(|r| r.map(|x| (x & 3) - 2))
        .collect();
    let compact_expected = reference(&compact);
    let bytes: Vec<_> = compact.as_flattened().iter().map(|&v| v as i8).collect();
    for mode in [
        PrivacyMode::ZkStructuralZeroSkip,
        PrivacyMode::ZkConstantTime,
    ] {
        let mut result = Vec::new();
        {
            let mut session = gpu.session.lock().unwrap();
            let _ctx = session.d.bind().unwrap();
            session.touch(mode);
            let ptr = session.ring;
            tree_stripe(
                &mut session,
                mode,
                Some(&key),
                Stripe::Short(ptr, &short),
                &mut result,
            )
            .unwrap();
            session.scrub().unwrap();
        }
        assert_eq!(result, [expected]);
        let before = gpu.last_times().upload_bytes;
        let product = gpu.radix4_blocks(&key, &bytes, mode).unwrap();
        assert_eq!(product, [compact_expected]);
        let payload = if mode == PrivacyMode::ZkStructuralZeroSkip {
            bytes.len() / 4
        } else {
            bytes.len()
        };
        let total = std::mem::size_of_val(&key[..]) + std::mem::size_of_val(&TREE_ROOTS) + payload;
        assert_eq!(gpu.last_times().upload_bytes - before, total as u64);
    }
}

#[test]
#[ignore = "requires CUDA and compiled PTX"]
fn streamed_range_matches_resident_rounds() {
    // Run both with the default schedule and with SPLIFF_RANGE_PITCH=8.
    let gpu = CudaAmpereEngine::try_new().unwrap();
    for narrow in [false, true] {
        compare_streamed_range(&gpu, narrow);
    }
}

fn compare_streamed_range(gpu: &CudaAmpereEngine, narrow: bool) {
    use spliff_prover::stage1::{range_pitch, DigitSource, Radix4Tail, Radix4Weights};
    use spliff_verify::pcs::layers::{Linear, Shape};

    let mode = PrivacyMode::ZkStructuralZeroSkip;
    let shape = Shape::new(1500, narrow).unwrap();
    let source = DigitSource {
        rings: shape.size / 8,
        narrow,
        read: &|i| {
            if i % 7 == 0 {
                [0; 64]
            } else {
                std::array::from_fn(|k| {
                    let x = ((i * 64 + k) * 40503) as i16;
                    i32::from(if narrow { x >> 1 } else { x })
                })
            }
        },
    };
    let handle = gpu.resident_digits(source, 2048, mode).unwrap();
    let mut digits = vec![0; shape.size * 64];
    handle.download(&mut digits).unwrap();
    let f = |i: usize| E4([i as u64 + 1, 2, P60 - 3, 5]);
    let linear = Linear::new(shape, &[E4::ONE; 17], f(9), E4::ZERO);
    let low: [_; 64] = std::array::from_fn(f);
    let high: Vec<_> = (0..2048).map(f).collect();
    let weights = || Radix4Weights {
        linear: &linear,
        high: &high,
        low: &low,
        tau_hi: &high,
        tau_lo: &low,
    };
    let input = Radix4Tail {
        digits: &digits,
        linear: &linear,
        high: &high,
        low: &low,
        tau_hi: &high,
        tau_lo: &low,
        table: std::array::from_fn(f),
        factors: std::array::from_fn(|i| [f(i), f(i + 1), f(i + 2)]),
    };
    let run = |resident: bool| {
        let mut rounds = Vec::new();
        let mut bind = |grid| {
            rounds.push(grid);
            Some([f(rounds.len()), f(4), f(5), f(6)])
        };
        let before = gpu.last_times().upload_bytes;
        let result = if resident {
            handle
                .range(weights())
                .unwrap()
                .tail(&input.table, &input.factors, &mut bind)
        } else {
            gpu.radix4_tail(&input, &mut bind)
        }
        .unwrap();
        (rounds, result, gpu.last_times().upload_bytes - before)
    };
    let (a, x, resident) = run(true);
    let (b, y, streamed) = run(false);
    assert_eq!(a, b);
    assert_eq!(x, y);
    // The resident eight-value schedule also stages two saved coins.
    let saved = if range_pitch(32) == 8 { 2 } else { 0 };
    let extra = saved * a.len() * std::mem::size_of::<E4>();
    assert_eq!(streamed + extra as u64 - resident, (digits.len() / 4) as u64);
}

#[cfg(feature = "spliff-apps")]
#[test]
#[ignore = "requires CUDA and compiled PTX"]
fn compiled_columns_match_interpreter() {
    use spliff_apps::hashes::{batch, Hash};
    let engine = CudaAmpereEngine::try_new().unwrap();
    let mut gpu = engine.session.lock().unwrap();
    let _ctx = gpu.d.bind().unwrap();
    let mut check = |bundle: &SrelBundle, stream: &dyn TableInputStream, statement: &[u8]| {
        let spec = &bundle.tables[0];
        let rows = stream.total_rows() as usize;
        let fast = Plan::compiled(bundle, 128).unwrap();
        let generic = Plan::build(spec, 1, 128, Work::Resident).unwrap();
        assert_eq!(
            (fast.words, fast.vwords, fast.pairs),
            (generic.words, generic.vwords, generic.pairs)
        );
        let mut capture = |mut plan: Plan| {
            plan.check_selectors(&spec.onehot_chunks, &[], 0).unwrap();
            let mut public = vec![0; rows * spec.public_ties.div_ceil(32) as usize];
            gpu.begin().unwrap();
            let (compute, invalid, program, ring) =
                (gpu.compute, gpu.invalid, gpu.program, gpu.ring);
            gpu.d.clear(compute, invalid, 4).unwrap();
            gpu.setup_copy(program, &plan.data).unwrap();
            gpu.enqueue(
                &plan,
                Source::Table(spec, stream),
                0,
                rows as u32,
                &[0; 32],
                0,
                1,
                &mut public,
                None,
            )
            .unwrap();
            let n = (plan.words + plan.vwords) as usize * 128;
            let [flag, data] = gpu.read_many([(invalid, 1), (ring, n)]).unwrap();
            assert_eq!(flag, [0], "{} {:?}", spec.name, plan.compiled);
            let data = data.to_vec();
            gpu.complete();
            assert!(check_public(
                statement,
                &mut 0,
                spec.public_ties as usize,
                &public
            ));
            public[0] ^= 1;
            assert!(!check_public(
                statement,
                &mut 0,
                spec.public_ties as usize,
                &public
            ));
            data
        };
        let reference = capture(generic);
        let actual = capture(fast);
        for (i, (a, b)) in reference.iter().zip(actual).enumerate() {
            assert_eq!(*a, b, "{} packed word {i}", spec.name);
        }
    };
    for (i, hash) in [Hash::Sha256, Hash::Blake3, Hash::Simon128, Hash::Keccak]
        .into_iter()
        .enumerate()
    {
        let w = batch(hash, 73, false).unwrap();
        check(&w.srel, w.streams()[0], &w.statement);
        if i < 3 {
            check(
                &SrelBundle::decode(FIXTURES[i]).unwrap(),
                w.streams()[0],
                &w.statement,
            );
        }
    }

    // Isolate the single-round fixture from the app's batch clock
    // extension. Use a zero state on phase 23 so its output is RC[23].
    struct Rounds;
    impl TableInputStream for Rounds {
        fn total_rows(&self) -> u64 {
            24
        }
        fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
            assert_eq!((start, n), (0, 24));
            for (i, x) in hints[..1600].iter_mut().enumerate() {
                *x = (i as u32).wrapping_mul(0x9e3779b9) & 0x7fffff;
            }
            for i in 0..24 {
                for j in [
                    1600 + i,
                    1624 + (i & 3),
                    1628 + ((i >> 2) & 3),
                    1632 + (i >> 4),
                ] {
                    hints[j] |= 1 << i;
                }
            }
            public[23 * 50] = 0x80008008;
            public[23 * 50 + 1] = 0x80000000;
        }
    }
    let mut statement = vec![0; 24 * 200];
    statement[23 * 200..][..8].copy_from_slice(&0x8000000080008008u64.to_le_bytes());
    check(
        &SrelBundle::decode(FIXTURES[3]).unwrap(),
        &Rounds,
        &statement,
    );
}

#[test]
#[ignore = "requires CUDA and compiled PTX"]
fn retained_partial_and_negacyclic_fold() {
    let gpu = CudaAmpereEngine::try_new().unwrap();
    for width in [1024, 2048, 4096, 8192] {
        let rings = 2 * width + 8;
        let mut digits = vec![0i8; 64 * rings];
        let mut reader = blake3::Hasher::new().finalize_xof();
        for row in digits.chunks_exact_mut(64) {
            let mut bytes = [0; 64];
            reader.fill(&mut bytes);
            row.copy_from_slice(&bytes.map(|b| (b & 3) as i8 - 2));
        }
        let weights: Vec<_> = (0..width)
            .map(|i| E4([P60 - 1, i as u64, 1 << 31, (P60 >> 1) + i as u64]))
            .collect();
        let coins: Vec<[i8; 64]> = (0..3)
            .map(|j| std::array::from_fn(|k| ((k + j) % 5) as i8 - 2))
            .collect();
        let source = spliff_prover::stage1::DigitSource {
            rings: rings / 8,
            narrow: false,
            read: &|i| {
                std::array::from_fn(|k| {
                    let offset = 512 * i + 8 * k;
                    let code = digits[offset..offset + 8]
                        .iter()
                        .rev()
                        .fold(0i32, |a, &v| 4 * a + 2 + i32::from(v));
                    code - 32768
                })
            },
        };
        let mode = PrivacyMode::ZkStructuralZeroSkip;
        assert!(matches!(
            gpu.resident_digits(source, width, PrivacyMode::ZkConstantTime),
            Err(ProveError::Unsupported)
        ));
        let handle = gpu.resident_digits(source, width, mode).unwrap();
        let mut restored = vec![0; digits.len()];
        handle.download(&mut restored).unwrap();
        assert_eq!(restored, digits);
        let uploaded = gpu.last_times().upload_bytes;
        let partials = handle.partials(&weights).unwrap();
        assert_eq!(
            gpu.last_times().upload_bytes - uploaded,
            (width * 32) as u64
        );
        let mut folded = vec![[0; 64]; width];
        handle.fold(&coins, &mut folded).unwrap();
        assert_eq!(
            gpu.last_times().upload_bytes - uploaded,
            (width * 32 + coins.len() * 64) as u64
        );
        let mut expected = vec![[0i64; 64]; width];
        for (j, block) in digits.chunks(64 * width).enumerate() {
            let mut sum = [E4::ZERO; 64];
            for (r, row) in block.chunks_exact(64).enumerate() {
                for (k, &v) in row.iter().enumerate() {
                    sum[k] = sum[k].add(weights[r].scale((P60 as i64 + i64::from(v)) as u64 % P60));
                    for (l, &a) in coins[j].iter().enumerate() {
                        expected[r][(k + l) % 64] +=
                            i64::from(v) * i64::from(a) * if k + l >= 64 { -1 } else { 1 };
                    }
                }
            }
            assert_eq!(partials[j], sum);
        }
        assert_eq!(folded, expected);
    }
}

#[test]
#[ignore = "requires CUDA and compiled PTX"]
fn narrow_zero_blocks_and_ragged_end() {
    let gpu = CudaAmpereEngine::try_new().unwrap();
    let mode = PrivacyMode::ZkStructuralZeroSkip;
    let key = vec![[1; 128]; S1_RANK * 2048];
    let source = spliff_prover::stage1::DigitSource {
        rings: 3 * 256 + 1,
        narrow: true,
        read: &|i| match i {
            256 => [-16384; 64],
            768 => [16383; 64],
            _ => [0; 64],
        },
    };
    let handle = gpu.resident_digits(source, 2048, mode).unwrap();
    let mut encoded = vec![0; source.rings * 512];
    handle.download(&mut encoded).unwrap();
    for (i, chunk) in encoded.chunks_exact(8).enumerate() {
        let v = (source.read)(i / 64)[i % 64] + 16384;
        for (j, &actual) in chunk.iter().enumerate() {
            assert_eq!(
                actual,
                ((v >> (2 * j)) & 3) as i8 - if j == 7 { 0 } else { 2 }
            );
        }
    }
    assert_eq!(
        handle.blocks(&key).unwrap(),
        gpu.radix4_blocks(&key, &encoded, mode).unwrap()
    );
    let bad = spliff_prover::stage1::DigitSource {
        read: &|_| [16384; 64],
        ..source
    };
    assert!(matches!(
        gpu.resident_digits(bad, 2048, mode),
        Err(ProveError::InvalidRow)
    ));
}

#[test]
#[ignore = "requires CUDA and compiled PTX"]
fn wide_spectra_keep_key_stride() {
    let gpu = CudaAmpereEngine::try_new().unwrap();
    let mut key = vec![[0u64; 128]; S1_RANK * 8192];
    for (i, row) in key.iter_mut().enumerate() {
        row.fill(1 + i as u64);
    }
    for width in [4096usize, 8192] {
        // Only coefficient 0 in the first digit ring of each tile is 1.
        // A final short block checks zero extension with a nonzero key.
        let source = spliff_prover::stage1::DigitSource {
            rings: width / 8 + 1,
            narrow: false,
            read: &|i| {
                let mut row = [0xaaaa - 32768; 64];
                if i % 256 == 0 {
                    row[0] += 1;
                }
                row
            },
        };
        let handle = gpu
            .resident_digits(source, width, PrivacyMode::ZkStructuralZeroSkip)
            .unwrap();
        let result = handle.blocks(&key).unwrap();
        assert_eq!(result.len(), 2);
        for j in 0..S1_RANK {
            let sum: u64 = (0..width).step_by(2048).map(|i| key[j * 8192 + i][0]).sum();
            assert_eq!(result[0][j], [sum; 128]);
            assert_eq!(result[1][j], key[j * 8192]);
        }
    }
}

#[test]
#[ignore = "requires CUDA and compiled PTX"]
fn factored_range_matches_dense_with_ragged_padding() {
    use spliff_prover::stage1::{DigitSource, Radix4Weights};
    use spliff_verify::{
        pcs::layers::{Linear, Shape},
        tensor_bin1::eq_e4,
    };
    let gpu = CudaAmpereEngine::try_new().unwrap();
    let f = |i: usize| E4([i as u64 + 1, 2, P60 - 3, 5]);
    // The pads on an exact power of two add one more tau variable.
    for (n, narrow) in [(1500usize, false), (2048, true)] {
        let shape = Shape::new(n, narrow).unwrap();
        let source = DigitSource {
            rings: shape.size / 8,
            narrow,
            read: &|i| {
                if i % 7 == 0 {
                    [0; 64]
                } else {
                    std::array::from_fn(|k| ((i * 64 + k) as i16 >> 1) as i32)
                }
            },
        };
        let handle = gpu
            .resident_digits(source, 2048, PrivacyMode::ZkStructuralZeroSkip)
            .unwrap();
        let point: Vec<_> = (0..n.next_power_of_two().ilog2() as usize + 6)
            .map(f)
            .collect();
        let tau: Vec<_> = (0..source.rings.next_power_of_two().ilog2() as usize)
            .map(|i| f(31 + i))
            .collect();
        let linear = Linear::new(shape, &point, f(9), E4::ZERO);
        let low = eq_e4(&point[..6]);
        let tau_lo = eq_e4(&tau[..6]);
        let run = |factored: bool| {
            let before = gpu.last_times().upload_bytes;
            let range = if factored {
                handle.range_from_points(&linear, &low, &tau_lo, &tau)
            } else {
                handle.range(Radix4Weights {
                    linear: &linear,
                    low: &low,
                    tau_lo: &tau_lo,
                    high: &eq_e4(&point[6..]),
                    tau_hi: &eq_e4(&tau),
                })
            }
            .unwrap();
            let quads = range.quads().to_vec();
            let mut rounds = Vec::new();
            let end = range
                .tail(
                    &std::array::from_fn(f),
                    &std::array::from_fn(|i| [f(i), f(i + 1), f(i + 2)]),
                    &mut |grid| {
                        rounds.push(grid);
                        Some([f(rounds.len()), f(4), f(5), f(6)])
                    },
                )
                .unwrap();
            ((quads, rounds, end), gpu.last_times().upload_bytes - before)
        };
        let (dense, full) = run(false);
        let (factored, short) = run(true);
        assert_eq!(dense, factored);
        assert!(short < full);
    }
}
