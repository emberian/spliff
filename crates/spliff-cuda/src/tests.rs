use super::*;
use spliff_core::{srel::SparseRow, BitSliceOp::*};

pub(crate) fn app_statement(name: &str, mut public: Vec<u8>, rows: &[u64]) -> Vec<u8> {
    public.extend_from_slice(b"SPLIFF-APP\x01");
    public.extend_from_slice(&(name.len() as u32).to_le_bytes());
    public.extend_from_slice(name.as_bytes());
    public.extend_from_slice(&0u64.to_le_bytes());
    for n in rows {
        public.extend_from_slice(&n.to_le_bytes());
    }
    public
}

struct Rows(u64);
impl TableInputStream for Rows {
    fn total_rows(&self) -> u64 {
        self.0
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(start + n as u64 <= self.0);
        let stride = n.div_ceil(32);
        assert_eq!(hints.len(), stride * 3);
        assert_eq!(public.len(), n);
        hints.fill(0);
        for (r, w) in public.iter_mut().enumerate() {
            let x = (start + r as u64).wrapping_mul(0x9e3779b97f4a7c15);
            *w = (x >> 61) as u32 & 1;
            for i in 0..3 {
                hints[i * stride + r / 32] |= (((x >> (i * 11)) as u32) & 1) << (r % 32);
            }
        }
    }
}

fn relation(wires: u32) -> TableSpec {
    TableSpec {
        name: "cuda-kat".into(),
        num_wires: wires,
        num_hints: 3,
        public_ties: 1,
        onehot_chunks: vec![],
        constraints: vec![
            SparseRow::product(vec![(6, 1)], 2, 3),
            SparseRow::linear(vec![(0, 1)]),
            SparseRow::product(vec![(12, 1)], 4, 9),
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
            And { dst: 6, a: 2, b: 3 },
            Xor { dst: 7, a: 3, b: 5 },
            Not { dst: 8, a: 4 },
            Maj3 {
                dst: 9,
                a: 6,
                b: 7,
                c: 8,
            },
            SkipAdd {
                dst_lo: 10,
                dst_hi: 11,
                inputs: [1, 2, 3, 4, 5, 6, 9],
            },
            And {
                dst: 12,
                a: 4,
                b: 9,
            },
        ],
    }
}

#[test]
fn plan_checks_addresses_and_only_skips_public_zeros() {
    use PrivacyMode::*;
    let mut spec = relation(65536);
    let p = Plan::new(&spec, 1, 1024, ZkStructuralZeroSkip).unwrap();
    assert_eq!(p.pairs, 4);
    assert_eq!(p.data[..8], [1, 0, 0, 0, 0, 0, 0, 0]);
    let p = Plan::new(&spec, 1, 256, ZkConstantTime).unwrap();
    assert_eq!(p.data[..8], [u32::MAX; 8]);
    spec.forward_schedule.push(Not { dst: 65536, a: 0 });
    assert!(Plan::new(&spec, 1, 128, ZkConstantTime).is_err());
    spec.forward_schedule.pop();
    for op in [Not { dst: 2, a: 0 }, Not { dst: 13, a: 14 }] {
        spec.forward_schedule.push(op);
        assert!(Plan::new(&spec, 1, 128, ZkConstantTime).is_err());
        spec.forward_schedule.pop();
    }
}

#[test]
fn selector_checks_cover_whole_rows_in_both_modes() {
    use PrivacyMode::*;
    let mut spec = relation(9000);
    let chunk = spliff_core::OneHotChunkSpec {
        base_wire: 255,
        log_width: 13,
    };
    spec.onehot_chunks.push(chunk);
    let dense = Plan::new(&spec, 2, 128, ZkConstantTime).unwrap();
    let sparse = Plan::new(&spec, 2, 128, ZkStructuralZeroSkip).unwrap();
    assert_eq!(dense.active_rings, dense.words / 8);
    assert_eq!(dense.hot_count, 0);
    assert_eq!((dense.hot_wide, sparse.hot_wide, sparse.hot_count), (0, 2, 4));
    let desc = (sparse.hot_offset + sparse.words) as usize;
    for (i, pair) in sparse.data[desc..desc + 8].chunks_exact(2).enumerate() {
        assert_eq!(pair[1] > 256, i < 2);
        assert!(pair[0] % 256 + pair[1] <= 8192);
    }
    for plan in [&dense, &sparse] {
        assert_eq!(plan.checks, 1);
        assert_eq!(&plan.data[plan.data.len() - 3..], &[255, 8192, 8192]);
    }
    let mut resident = Plan::build(&spec, 1, 128, Work::Resident).unwrap();
    resident
        .check_selectors(&[chunk], &[(0, chunk, 8000), (0, chunk, 8100)], 0)
        .unwrap();
    assert_eq!(&resident.data[resident.data.len() - 3..], &[255, 8192, 8000]);
    let trace = Plan::build(&spec, 2, 128, Work::Trace).unwrap();
    assert_eq!((trace.hot_count, trace.pairs, trace.vwords), (0, 0, 0));
    assert_eq!(trace.data.len(), trace.pair_offset as usize);
    spec.onehot_chunks[0].log_width = 32;
    assert!(Plan::new(&spec, 1, 128, ZkConstantTime).is_err());
}

#[test]
fn public_planes_overwrite_padding_and_partial_words() {
    for (n, bits) in [(0usize, 33usize), (1, 1), (31, 65), (32, 32), (67, 127)] {
        let pitch = bits.div_ceil(32);
        let stride = n.div_ceil(32);
        let rows: Vec<_> = (0..n * pitch)
            .map(|i| (i as u32).wrapping_mul(0x9e3779b9))
            .collect();
        let mut actual = vec![u32::MAX; bits * stride];
        spliff_cpu::panel::pack_public_planes(&rows, n, bits, &mut actual);
        let mut expected = vec![0; bits * stride];
        for r in 0..n {
            for b in 0..bits {
                let bit = (rows[r * pitch + b / 32] >> (b % 32)) & 1;
                expected[b * stride + r / 32] |= bit << (r % 32);
            }
        }
        assert_eq!(actual, expected);
    }
}

#[test]
fn four_product_reduction_is_exact() {
    use spliff_core::{B4_P1, B4_P2};
    for p in [B4_P1, B4_P2] {
        let m = u128::from(p);
        let radix = 1u128 << 64;
        let reciprocal = (radix - 1) / m;
        let limit = 4 * m * m;
        assert!(4 * (m - 1).pow(2) + m - 1 < limit && limit < radix);
        // For every v < limit, the error before flooring the quotient
        // is v*(radix - reciprocal*m)/(m*radix). Bound it at the largest
        // v, so the quotient is at most one low throughout the interval.
        let gap = radix - reciprocal * m;
        assert!((limit - 1) * gap < m * radix);
        assert!(2 * m < 1 << 32);
        let check = |v: u128| {
            let q = (v * reciprocal) >> 64;
            let r = (v as u32).wrapping_sub((q as u32).wrapping_mul(p));
            assert_eq!(r.min(r.wrapping_sub(p)), (v % m) as u32);
        };
        // Exercise low-word wrap, the correction at multiples, and the
        // accumulator bound, including quotients that exceed 32 bits.
        for v in [0, 1, 4 * (m - 1).pow(2) + m - 1, limit - 1, radix - 1] {
            check(v);
        }
        for i in 1..=65536u128 {
            let multiple = (i * (4 * m - 1) / 65536) * m;
            for v in [multiple - 1, multiple, multiple + 1] {
                check(v);
            }
        }
    }
}

#[test]
fn shoup_tables_match_direct_odd_roots() {
    use spliff_core::{B4_P1, B4_P2};
    let roots = [949217896, 665670555];
    let t = plan::twiddles(roots);
    for ((tab, p), psi) in t
        .chunks_exact(plan::TWIDDLE_WORDS / 2)
        .zip([B4_P1, B4_P2])
        .zip(roots)
    {
        let mul = |a: u32, b: u32| (a as u64 * b as u64 % p as u64) as u32;
        for j in 0..8 {
            let row = &tab[32 * j..32 * (j + 1)];
            for byte in 0..256usize {
                let sum = (0..8)
                    .filter(|i| byte & (1 << i) != 0)
                    .map(|i| u64::from(row[(i / 4) * 16 + (1 << (i % 4))]))
                    .sum::<u64>();
                let got = row[byte & 15] + row[16 + (byte >> 4)];
                assert_eq!(got % p, (sum % u64::from(p)) as u32);
            }
        }
        let mut w = psi;
        for slot in 0..256 {
            let mut x = 1;
            for i in 0..256 {
                let bit = i / 32;
                let mut y = tab[(slot % 8) * 32 + (bit / 4) * 16 + (1 << (bit % 4))];
                for stage in 0..5 {
                    let half = 8 << stage;
                    if i & (128 / half) != 0 {
                        let lane = ((slot / 4) as u8).reverse_bits() as usize >> 3;
                        let j = (8 + stage * 8 + 2 * (slot % 4)) * 32 + lane;
                        let q = ((tab[j + 32] as u64 * y as u64) >> 32) as u32;
                        y = y.wrapping_mul(tab[j]).wrapping_sub(q.wrapping_mul(p));
                        if y >= p {
                            y -= p;
                        }
                        if slot & half != 0 && y != 0 {
                            y = p - y;
                        }
                    }
                }
                assert_eq!(y, x, "prime {p} slot {slot}, basis {i}");
                x = mul(w, x);
            }
            w = mul(w, mul(psi, psi));
        }
    }
}

#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn ampere_parity() {
    let engine = CudaAmpereEngine::try_new().unwrap();
    let cpu = spliff_cpu::CpuEngine::scalar();
    for (width, n, seed) in [
        (13, 0, 0),
        (13, 31, 1),
        (13, 128 * 64 * 2 + 33, 255),
        (1025, 65, 5),
        (1024, 8192, 6),
        (32771, 131, 29),
        (65536, 3, 42),
        (513, 97, 78),
        (65539, 2, 17),
        (524288, 1, 71),
    ] {
        let mut spec = relation(width);
        if width == 513 {
            spec.constraints.retain(|r| r.mul_pair.is_none());
        }
        if width > 65536 {
            if width > 65539 {
                spec.forward_schedule.push(Not {
                    dst: width - 1,
                    a: 0,
                });
            }
            spec.forward_schedule.push(Xor {
                dst: 65538,
                a: 5,
                b: 1,
            });
            spec.forward_schedule.push(Not {
                dst: 65537,
                a: 65538,
            });
        }
        let rows = Rows(n);
        let reference =
            cpu.prove_table_fused(1, &spec, &rows, &[seed; 32], PrivacyMode::ZkConstantTime);
        for mode in [
            PrivacyMode::ZkStructuralZeroSkip,
            PrivacyMode::ZkConstantTime,
        ] {
            let got = engine
                .try_prove_table(1, &spec, &rows, &[seed; 32], mode)
                .unwrap();
            assert_eq!(got.num_panels, reference.num_panels);
            assert_eq!(got.pack_rows, reference.pack_rows);
            for (i, (x, y)) in got.folded_z.iter().zip(&reference.folded_z).enumerate() {
                assert_eq!(x, y, "width {width} n {n} z[{i}]");
            }
            assert_eq!(got.folded_z.len(), reference.folded_z.len());
            assert_eq!(got.folded_b4_cm.len(), spliff_core::field::B4_RANK);
            for (i, (a, b)) in got
                .folded_b4_cm
                .iter()
                .zip(&reference.folded_b4_cm)
                .enumerate()
            {
                for k in 0..256 {
                    assert_eq!(a.p1[k], b.p1[k], "width {width} n {n} rank {i} slot {k} p1");
                    assert_eq!(a.p2[k], b.p2[k], "width {width} n {n} rank {i} slot {k} p2");
                }
            }
            assert_eq!(
                got.panel_commitments_digest, reference.panel_commitments_digest,
                "width {width} n {n}"
            );
            got.telemetry.assert_no_reread_regression();
            eprintln!("n={n} width={width} {mode:?} {:?}", engine.last_times());
        }
    }
}

#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn compact_hash_kats() {
    use CompactHash::*;
    let engine = CudaAmpereEngine::try_new().unwrap();
    let mut data = vec![
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    data.resize(24, 0);
    let mut sha = data.clone();
    sha[8] = 0x61626380;
    sha[23] = 24;
    let blake = blake3::hash(&[0; 64])
        .as_bytes()
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect::<Vec<_>>();
    for (hash, input, output) in [
        (
            Sha256,
            sha,
            vec![
                0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61,
                0xf20015ad,
            ],
        ),
        (Blake3, data, blake),
        (
            Simon128,
            vec![0x20737265, 0x63736564, 0x61727420, 0x6c6c6576],
            vec![0x1e54fe3f, 0x49681b1e, 0xf84e0bbc, 0x65aa832a],
        ),
        (
            Keccak,
            vec![0; 50],
            vec![0x40e1dde7, 0xf1258f79, 0x33c0478a, 0x84d5ccf9],
        ),
    ] {
        let got = engine.compact_stage1(hash, &input, &[1; 32], 256).unwrap();
        assert_eq!(
            engine
                .session
                .lock()
                .unwrap()
                .first_output(output.len())
                .unwrap(),
            output,
            "{hash:?}"
        );
        let n = hash.dimensions().0;
        let key = spliff_core::b4::BlockKey::new(got.folded_z.len().div_ceil(256));
        spliff_prover::bridge::Bridge::checked(&key, &got).expect("inconsistent compact B4 fold");
        assert!(got.folded_z[n..].iter().all(|&x| x == 0));
        assert_eq!(got.folded_z.len(), n * got.pack_rows as usize);
        if hash != Keccak {
            let scale = got.folded_z.iter().copied().find(|&x| x != 0).unwrap();
            for i in 0..input.len() * 32 {
                assert_eq!(
                    got.folded_z[i],
                    scale * ((input[i / 32] >> (i % 32)) & 1) as i32
                );
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn receipt_roundtrip() {
    use spliff_core::SrelBundle;
    use spliff_verify::VerifierKey;
    use std::time::Instant;
    let engine = CudaAmpereEngine::try_new().unwrap();
    let relation = SrelBundle {
        name: "cuda-roundtrip".into(),
        tables: vec![relation(13)],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let mut public = [0; 16];
    let rows = Rows(16);
    rows.fill_batch(0, 16, &mut public, &mut [0; 3]);
    let statement = public
        .into_iter()
        .enumerate()
        .fold(0u16, |n, (i, v)| n | ((v as u16) << i))
        .to_le_bytes();
    let statement = app_statement(&relation.name, statement.to_vec(), &[rows.total_rows()]);
    let vk = VerifierKey::from_srel(relation.clone());
    let mut times = vec![];
    for trial in 0..6 {
        let start = Instant::now();
        let proof = spliff_prover::try_prove_relation(
            &engine,
            &relation,
            &statement,
            &[&rows],
            PrivacyMode::ZkConstantTime,
        )
        .expect("CUDA-backed SPLF60 roundtrip");
        let prove = start.elapsed().as_secs_f64() * 1000.;
        assert!(proof.starts_with(spliff_core::PROOF_MAGIC) && proof.len() > 72);
        let start = Instant::now();
        assert!(vk.verify(&statement, &proof));
        let verify = start.elapsed().as_secs_f64() * 1000.;
        if trial > 0 {
            times.push((proof.len(), prove, verify));
        }
        let mut wrong = statement.clone();
        wrong[0] ^= 1;
        assert!(!vk.verify(&wrong, &proof));
        let mut damaged = proof;
        let pos = damaged.len() / 2;
        damaged[pos] ^= 1;
        assert!(!vk.verify(&statement, &damaged));
    }
    times.sort_by_key(|t| t.0);
    let size = times[2].0;
    times.sort_by(|a, b| a.1.total_cmp(&b.1));
    let prove = times[2].1;
    times.sort_by(|a, b| a.2.total_cmp(&b.2));
    eprintln!(
        "16 rows, 13 wires, 5 medians: proof {size} B, prove {prove:.4} ms, verify {:.4} ms",
        times[2].2
    );
}

#[cfg(feature = "spliff-apps")]
#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn hash_application_parity() {
    use spliff_apps::hashes::{batch, Hash::*};
    let engine = CudaAmpereEngine::try_new().unwrap();
    let cpu = spliff_cpu::CpuEngine::scalar();
    for hash in [Sha256, Blake3, Simon128, Keccak] {
        let w = batch(hash, 2, false).unwrap();
        for (spec, stream) in w.srel.tables.iter().zip(w.streams()) {
            let expected =
                cpu.prove_table_fused(0, spec, stream, &[5; 32], PrivacyMode::ZkConstantTime);
            let got = engine
                .try_prove_table(0, spec, stream, &[5; 32], PrivacyMode::ZkStructuralZeroSkip)
                .unwrap();
            assert_eq!(
                got.panel_commitments_digest, expected.panel_commitments_digest,
                "{hash:?} transcript"
            );
            assert!(got.folded_z == expected.folded_z, "{hash:?} integer fold");
            assert!(
                got.folded_b4_cm == expected.folded_b4_cm,
                "{hash:?} commitment"
            );
        }
    }
}

#[test]
#[ignore = "requires sm_86 CUDA and freshly compiled PTX"]
fn composite_range_parity() {
    let mut e = spliff_cpu::composite::CompositeEngine::new(0);
    e.add(
        CudaAmpereEngine::try_new().unwrap(),
        std::time::Duration::from_millis(1),
    );
    let cpu = spliff_cpu::CpuEngine::new();
    for (width, rows) in [(13, 8192 * 2 + 713), (32769, 128 * 10 + 17)] {
        let spec = relation(width);
        let run = |engine: &dyn FusedTableEngine| {
            engine.prove_table_fused(
                7,
                &spec,
                &Rows(rows),
                &[101; 32],
                PrivacyMode::ZkStructuralZeroSkip,
            )
        };
        let expected = run(&cpu);
        let got = run(&e);
        assert_eq!(expected.folded_z, got.folded_z);
        assert_eq!(expected.folded_b4_cm, got.folded_b4_cm);
        assert_eq!(
            expected.panel_commitments_digest,
            got.panel_commitments_digest
        );
    }
}

#[cfg(feature = "spliff-apps")]
#[test]
#[ignore = "requires sm_86 CUDA and freshly compiled PTX"]
fn composite_resident_sessions() {
    use spliff_apps::hashes::{batch, Hash};
    use spliff_cpu::composite::CompositeEngine;
    use spliff_prover::stage1::FoldedLayout;
    use spliff_verify::links::fold::Layout;

    // The CPU is deliberately first in cost order. It can produce packed
    // images, but must decline each of the three device sessions.
    let mut fleet = CompositeEngine::new(1);
    fleet.add(
        CudaAmpereEngine::try_new().unwrap(),
        std::time::Duration::from_millis(50),
    );
    let n = 8193;
    let w = batch(Hash::Sha256, n, false).unwrap();
    let s = &w.srel;
    let inputs = w.streams();
    let mode = PrivacyMode::ZkConstantTime;
    let (l, shape) = spliff_verify::b4_folded::layout(s, n, &w.statement).unwrap();
    let fl = FoldedLayout::for_schedule(s, &l, Some(&shape)).unwrap();
    let mut b4 = fleet
        .resident_b4_fold(s, &fl, &inputs, &w.statement, mode)
        .unwrap();
    assert!(!b4.b4_images().unwrap().is_empty());
    drop(b4);
    let l = Layout::for_folded(s, vec![n], &w.statement, false).unwrap();
    let fl = FoldedLayout::new(s, &l).unwrap();
    let pm60 = fleet
        .resident_fold(s, &fl, &inputs, &w.statement, mode)
        .unwrap();
    drop(pm60);

}

#[cfg(feature = "spliff-apps")]
#[test]
#[ignore = "requires sm_86 CUDA and freshly compiled PTX"]
fn standalone_b4_parity() {
    use spliff_apps::hashes::{batch, Hash};
    use spliff_core::{SpliffProof, TerminalProfile};
    use spliff_verify::VerifierKey;
    // Nine panels exercise nonzero row padding, seven absent panels,
    // 256-bit per-row alignment and the full 1024-column projection.
    let w = batch(Hash::Sha256, 8193, false).unwrap();
    let vk = VerifierKey::from_srel(w.srel.clone());
    let run = |engine: &dyn FusedTableEngine| {
        let receipt = spliff_prover::prove_b4_standalone_with_engine(
            engine,
            &vk,
            &w.statement,
            &w.streams(),
            PrivacyMode::ZkConstantTime,
            TerminalProfile::ZeroAbortZk,
        )
        .unwrap();
        assert!(vk.verify_hiding(&w.statement, &receipt, TerminalProfile::ZeroAbortZk));
        let proof = SpliffProof::from_bytes(&receipt).unwrap();
        assert!(!proof.needs_replay());
        proof
    };
    let gpu = CudaAmpereEngine::try_new().unwrap();
    let actual = run(&gpu);
    let expected = run(&spliff_cpu::CpuEngine::new());
    // Fresh tree blinds enter stage1_digest before the first projection.
    let layout = |p: &SpliffProof| {
        p.tables
            .iter()
            .map(|t| (t.table_idx, t.active_rows, t.num_panels, t.pack_rows))
            .collect::<Vec<_>>()
    };
    assert_eq!(layout(&actual), layout(&expected));
    // Hiding masks are sampled independently on each backend.
    assert_eq!(actual.sumcheck_rounds.len(), expected.sumcheck_rounds.len());
    assert_eq!(actual.statement_digest, expected.statement_digest);
    assert_eq!(actual.vk_digest, expected.vk_digest);
    assert_eq!(actual.columns, expected.columns);
    // A resident session returns both 32-bit Y and all the B4 images.
    let bytes = 1024 * (spliff_prover::stage1::BIN1_R + spliff_core::b4::IMAGE) * 4;
    assert!(gpu.last_times().download_bytes >= bytes as u64);
    let (l, shape) = spliff_verify::b4_folded::layout(&vk.srel, 8193, &w.statement).unwrap();
    let fl = spliff_prover::stage1::FoldedLayout::for_schedule(&vk.srel, &l, Some(&shape))
        .unwrap();
    let mut state = gpu
        .resident_b4_fold(
            &vk.srel,
            &fl,
            &w.streams(),
            &w.statement,
            PrivacyMode::ZkConstantTime,
        )
        .unwrap();
    // The active bit sums to 130048 on every full panel. Narrowing
    // without checking first would silently turn it into -1024.
    assert!(state.fold(&vec![[127; 18]; fl.k]).is_err());
}

#[test]
fn unsigned_imma_diagonals() {
    // Independent of the driver. The accumulation bound includes the
    // widest shared layout and byte values above the signed i8 limit.
    let rings = crate::plan::KEY_BITS.div_ceil(256);
    let panel = crate::plan::MAX_WIDTH.div_ceil(256);
    assert!(4 * panel * 255 * 255 < (1 << 29));
    assert!(4 * rings * 255 * 255 < (1 << 30));
    for p in spliff_core::b4::PRIMES.map(u64::from) {
        for len in [1, 31, 32, 33, 238, 256, 257, panel, rings] {
            let mut d = [0u32; 7];
            let mut expected = 0u64;
            for i in 0..len {
                let x = if i % 3 == 0 {
                    p - 1
                } else {
                    (i as u64 * 0x9e3779b9) % p
                };
                let k = if i % 5 == 0 {
                    p - 1
                } else {
                    (i as u64 * 0x7654321 + 0xffffff) % p
                };
                expected = (expected + x * k) % p;
                for (a, u) in (x as u32).to_le_bytes().iter().enumerate() {
                    for (b, v) in (k as u32).to_le_bytes().iter().enumerate() {
                        d[a + b] += u32::from(*u) * u32::from(*v);
                    }
                }
            }
            let d = d.map(u64::from);
            let lo = d[0] + (d[1] << 8) + (d[2] << 16) + (d[3] << 24);
            let hi = (lo >> 32) + d[4] + (d[5] << 8) + (d[6] << 16);
            let radix = (1u64 << 32) % p;
            let v =
                (lo & 0xffffffff) + (hi & 0xffffffff) * radix + (hi >> 32) * (radix * radix % p);
            assert!(v < 1 << 61);
            assert_eq!(v % p, expected);
        }
    }
}

#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn pointer_gather_parity() {
    use spliff_core::OneHotChunkSpec;
    struct Pointers;
    impl TableInputStream for Pointers {
        fn total_rows(&self) -> u64 {
            102
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], hints: &mut [u32]) {
            for i in 0..n {
                for (offset, mask) in [(0, 3), (4, 255), (260, 8191)] {
                    let idx = ((start as usize + i) * 977 + 8191) & mask;
                    hints[(offset + idx) * n.div_ceil(32) + i / 32] |= 1 << (i % 32);
                }
            }
        }
    }
    // Packed subrows shift all boundaries. Interleave dense and sparse
    // coefficients and include a pointer spanning more than 32 rings.
    let mut spec = TableSpec {
        name: "vm-pointers".into(),
        num_wires: 20272,
        num_hints: 8452,
        public_ties: 0,
        constraints: vec![],
        forward_schedule: vec![Not { dst: 817, a: 0 }],
        onehot_chunks: vec![
            OneHotChunkSpec {
                base_wire: 254,
                log_width: 2,
            },
            OneHotChunkSpec {
                base_wire: 512,
                log_width: 8,
            },
            OneHotChunkSpec {
                base_wire: 821,
                log_width: 13,
            },
        ],
    };
    for (hint_idx, dst) in (254..258).chain(512..768).chain(821..9013).enumerate() {
        spec.forward_schedule.push(Hint {
            dst,
            hint_idx: hint_idx as u32,
        });
    }
    let gpu = CudaAmpereEngine::try_new().unwrap();
    let run = |e: &dyn FusedTableEngine, m| e.prove_table_fused(0, &spec, &Pointers, &[83; 32], m);
    let want = run(
        &spliff_cpu::CpuEngine::scalar(),
        PrivacyMode::ZkConstantTime,
    );
    for mode in [
        PrivacyMode::ZkConstantTime,
        PrivacyMode::ZkStructuralZeroSkip,
    ] {
        let got = run(&gpu, mode);
        assert!(got.folded_b4_cm == want.folded_b4_cm);
        assert!(got.folded_z == want.folded_z);
        assert_eq!(got.panel_commitments_digest, want.panel_commitments_digest);
    }
}

#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn replay_rejects_empty_and_split_multi_hot_rows() {
    let engine = CudaAmpereEngine::try_new().unwrap();
    let mut spec = relation(9000);
    spec.onehot_chunks.push(spliff_core::OneHotChunkSpec {
        base_wire: 255,
        log_width: 13,
    });
    for len in 0..=2 {
        for mode in [PrivacyMode::ZkConstantTime, PrivacyMode::ZkStructuralZeroSkip] {
            let result = engine.try_prove_table(0, &spec, &Rows(33), &[9; 32], mode);
            assert_eq!(result.is_ok(), len == 1);
        }
        if len < 2 {
            spec.forward_schedule.push(Not {
                dst: [255, 8446][len],
                a: 0,
            });
        }
    }
}

#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn global_tile_and_affine() {
    let engine = CudaAmpereEngine::try_new().unwrap();
    let cpu = spliff_cpu::CpuEngine::new();
    let mut t = relation(259);
    t.constraints
        .push(SparseRow::affine_bit(vec![(1, 1), (4, -1)]));
    let rows = Rows(133);
    let mode = PrivacyMode::ZkConstantTime;
    let cols: Vec<Vec<u8>> = (0..37)
        .map(|i| {
            let mut v = vec![0; 65536 + 259];
            v[1] = 1;
            v[65539 + i * 7] = 1;
            v
        })
        .collect();
    let chunks = [spliff_core::OneHotChunkSpec {
        base_wire: 65539,
        log_width: 8,
    }];
    let check = |e: &dyn FusedTableEngine| {
        let mut words = Vec::new();
        e.trace_table(&t, &rows, mode, &mut |_, _, w| {
            words.extend_from_slice(w);
            Ok(())
        })
        .unwrap();
        let image = e.commit_binary(&cols, &chunks, mode).unwrap();
        let replay = e.prove_table_fused(0, &t, &rows, &[9; 32], mode);
        (words, image, replay.panel_commitments_digest)
    };
    assert!(check(&cpu) == check(&engine));
}

#[test]
#[ignore = "requires a CUDA sm_86 driver and compiled PTX"]
fn resident_parity() {
    use spliff_core::{SpliffProof, SrelBundle, TerminalProfile};
    use spliff_prover::folded::prove_folded_standalone_with_engine;
    use spliff_verify::VerifierKey;

    let mut wide = relation(32773);
    wide.forward_schedule.push(Xor {
        dst: 32772,
        a: 3,
        b: 1,
    });
    wide.constraints
        .push(SparseRow::affine_bit(vec![(1, 1), (3, -1)]));
    let s = SrelBundle {
        name: "resident-parity".into(),
        tables: vec![wide, relation(65)],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let rows = [Rows(33), Rows(159)];
    let streams: [&dyn TableInputStream; 2] = [&rows[0], &rows[1]];
    let mut statement = vec![0; 24];
    let mut offset = 0;
    for stream in streams {
        let n = stream.total_rows() as usize;
        let mut public = vec![0; n];
        stream.fill_batch(0, n, &mut public, &mut vec![0; 3 * n.div_ceil(32)]);
        for v in public {
            statement[offset / 8] |= (v as u8) << (offset % 8);
            offset += 1;
        }
    }
    let statement = app_statement(&s.name, statement, &streams.map(|s| s.total_rows()));
    let engine = CudaAmpereEngine::try_new().unwrap();
    let vk = VerifierKey::from_srel(s);
    let layout =
        spliff_verify::links::fold::Layout::new(&vk.srel, vec![33, 159], &statement).unwrap();
    let fl = spliff_verify::folded::FoldedLayout::new(&vk.srel, &layout).unwrap();
    // The wide trace has whole zero columns and a final word that is
    // nonzero in only some warps. Compare before proof randomization.
    {
        use spliff_prover::stage1::{TensorBin1, S1_BLOCK, S1_RANK};
        let key: Vec<_> = (0..S1_BLOCK * S1_RANK)
            .map(|c| std::array::from_fn(|i| (64 * c + i + 1) as u64))
            .collect();
        let mut tr = spliff_core::Transcript::new(&[0; 32], &[1; 32]);
        let j = TensorBin1::new(&mut tr, fl.log_j).unwrap();
        let alpha = vec![std::array::from_fn(|i| if i % 2 == 0 { 127 } else { -127 }); fl.k];
        let contractions = |mode| {
            let mut state = engine
                .resident_fold(&vk.srel, &fl, &streams, &statement, mode)
                .unwrap();
            let images = state.images(&key).unwrap();
            let yg = state.project(&j).unwrap();
            let z = state.fold(&alpha).unwrap();
            assert_eq!(&z[1][1][..2], &[16256, -16256]);
            assert_eq!(&z[1][66][..2], &[31 * 127, -31 * 127]);

            // Two full masks, a lone high bit, then a completely empty
            // stripe reusing the same scratch and prepared key.
            let ones = vec![[1; 128]; 2048 * S1_RANK];
            let mut digits = vec![[0; 64]; 2048];
            for (i, ring) in digits[..64].iter_mut().enumerate() {
                ring[i] = 1;
            }
            digits[2047][0] = -1;
            let tree = state.tree_batch(Some(&ones), &digits).unwrap();
            let expected = spliff_core::field::ntt16::forward_binary(u64::MAX - 1);
            assert_eq!(tree[0], [expected; S1_RANK]);
            digits.fill([0; 64]);
            assert_eq!(
                state.tree_batch(None, &digits).unwrap()[0],
                [[0; 128]; S1_RANK]
            );
            (images, yg, z)
        };
        let dense = contractions(PrivacyMode::ZkConstantTime);
        assert!(dense.0[0].iter().any(|r| *r != [0; 64]));
        assert!(contractions(PrivacyMode::ZkStructuralZeroSkip) == dense);
    }
    let run = |vk: &VerifierKey, backend: Option<&dyn FusedTableEngine>| {
        let proof = prove_folded_standalone_with_engine(
            backend,
            vk,
            &statement,
            &streams,
            PrivacyMode::ZkConstantTime,
            TerminalProfile::ZeroAbortZk,
        )
        .unwrap();
        assert!(vk.verify_hiding(&statement, &proof, TerminalProfile::ZeroAbortZk));
        SpliffProof::from_bytes(&proof).unwrap()
    };
    let cpu = run(&vk, None);
    let gpu = run(&vk, Some(&engine));
    assert!(!gpu.needs_replay());
    assert_eq!(cpu.columns, gpu.columns);
    // Hiding randomizes the tree banks and sumcheck messages as well
    // as the terminal opening. Compare the public binding and dimensions.
    assert_eq!(gpu.columns, 3);
    assert_eq!(cpu.cascade_commitments.len(), gpu.cascade_commitments.len());
    assert_eq!(cpu.statement_digest, gpu.statement_digest);
    assert_eq!(cpu.vk_digest, gpu.vk_digest);
    assert_eq!(cpu.sumcheck_rounds.len(), gpu.sumcheck_rounds.len());
    let times = engine.last_times();
    let expected_download = |fl: &spliff_prover::stage1::FoldedLayout| {
        // The layout may group several narrow panels per C image.
        // Only trace validity returns a flag. At K=128 the signed fold fits directly.
        assert_eq!((fl.k, fl.z_digits), (128, 1));
        let expected = 4
            + 128 * spliff_prover::stage1::BIN1_R as u64 * 4
            + 128 * 129 * 4
            + (32773 + 2 * 65) * 36;
        // Only large trees use 2048-ring stripes. Also count their first
        // level output, 128 frequency values per rank per live block.
        let blocks: usize = [fl.c_total, fl.z_total]
            .into_iter()
            .filter(|&n| spliff_verify::pcs::block_width_for_tree(n) == 2048)
            .map(|n| n.div_ceil(2048))
            .sum();
        let images: usize = (0..fl.n.len())
            .map(|t| fl.c_panels(t) * fl.k * fl.sb_cnt[t])
            .sum();
        let rank = spliff_prover::stage1::S1_RANK;
        // Each retained source returns one E4 per logical ring. The zero
        // suffix of its final PCS block stays on the device.
        let projected: usize = [fl.c_total, fl.z_total]
            .into_iter()
            .filter(|&n| spliff_verify::pcs::block_width_for_tree(n) == 2048)
            .sum();
        // Constant-time layers use the streamed physical tiles. Short
        // 1024-ring layers stay on the host, wider blocks return one
        // spectrum for each 2048-ring part before the host combines them.
        use spliff_verify::pcs::layers::{Layer, Shape};
        let mut shape = Shape::new(fl.w0_total, true).unwrap();
        let mut digit_blocks = 0;
        while !shape.leaf() {
            let layer = Layer::new(shape).unwrap();
            digit_blocks += layer.m * (layer.r_blk / spliff_verify::pcs::PCS_BLOCK);
            shape = layer.next;
        }
        expected
            + (images * rank * 512 + (blocks + digit_blocks) * rank * 128 * 8 + projected * 32)
                as u64
    };
    let expected = expected_download(&fl);
    assert_eq!(times.download_bytes, expected);

    // The active bit and a delta at the far end of the wide table
    // require exactly two gathered words per padded row.
    let mut linked = vk.srel.clone();
    linked.twist_memories.push(spliff_core::TwistMemSpec {
        name: "far-delta".into(),
        log_cells: 0,
        block_words: 1,
        accessor_table: 0,
        addr_chunks: vec![],
        delta_wires: vec![(32772, 1), (3, -1)],
    });
    // Hint 0 is the low bit of an odd multiple of the row index.
    // The increments +1, -1, ... give exactly that bit before each write.
    linked.hotwire = Some(spliff_core::srel::HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings: vec![spliff_core::srel::WireLink::Memory(0, 3, 1)],
    });
    let linked = VerifierKey::from_srel(linked);
    let cpu = run(&linked, None);
    let gpu = run(&linked, Some(&engine));
    assert_eq!(cpu.sumcheck_rounds.len(), gpu.sumcheck_rounds.len());
    // Link masks can enlarge C, the retained projection and W0.
    // Compute those sizes from the linked statement before counting
    // the two gathered words for each padded row.
    let layout =
        spliff_verify::links::fold::Layout::new(&linked.srel, vec![33, 159], &statement).unwrap();
    let linked_fl = spliff_prover::stage1::FoldedLayout::new(&linked.srel, &layout).unwrap();
    assert_eq!(
        engine.last_times().download_bytes,
        expected_download(&linked_fl) + 2 * 128 * 8,
    );
}

fn reused_scratch() -> TableSpec {
    let mut spec = relation(8192);
    for i in 0..4097 {
        // In-place operations and two destinations. Force slot reuse
        // while retaining a physical copy of every independent result.
        spec.forward_schedule.extend([
            Not {
                dst: 13,
                a: 3 + i % 3,
            },
            Xor {
                dst: 13,
                a: 13,
                b: 4,
            },
            SkipAdd {
                dst_lo: 13,
                dst_hi: 14,
                inputs: [13, 4, 5, 3, 1, 4, 13],
            },
            Xor {
                dst: i + 15,
                a: 13,
                b: 14,
            },
        ]);
    }
    spec
}

#[test]
fn planner_breaks_false_scratch_dependencies() {
    let spec = reused_scratch();
    let p = Plan::build(&spec, 1, 128, Work::Resident).unwrap();
    assert!(p.groups < 128, "dependency depth {}", p.groups);
}

#[test]
#[ignore = "requires sm_86 CUDA and freshly compiled PTX"]
fn scratch_reuse_preserves_last_write() {
    let spec = reused_scratch();
    let gpu = CudaAmpereEngine::try_new().unwrap();
    let expected = spliff_cpu::CpuEngine::scalar().prove_table_fused(
        0,
        &spec,
        &Rows(97),
        &[52; 32],
        PrivacyMode::ZkConstantTime,
    );
    for mode in [
        PrivacyMode::ZkConstantTime,
        PrivacyMode::ZkStructuralZeroSkip,
    ] {
        let got = gpu
            .try_prove_table(0, &spec, &Rows(97), &[52; 32], mode)
            .unwrap();
        assert_eq!(got.folded_z, expected.folded_z);
        assert_eq!(got.folded_b4_cm, expected.folded_b4_cm);
        assert_eq!(
            got.panel_commitments_digest,
            expected.panel_commitments_digest
        );
    }
}

#[cfg(feature = "spliff-apps")]
#[test]
#[ignore = "requires sm_86 CUDA and freshly compiled PTX"]
fn hiding_radix4_roundtrip() {
    use spliff_apps::hashes::{batch, Hash};
    use spliff_core::TerminalProfile;
    use spliff_verify::VerifierKey;

    let gpu = CudaAmpereEngine::try_new().unwrap();
    let profile = TerminalProfile::ZeroAbortZk;
    let w = batch(Hash::Blake3, 1025, false).unwrap();
    let vk = VerifierKey::from_srel(w.srel.clone());
    let mut proof = spliff_prover::folded::prove_folded_standalone_with_engine(
        Some(&gpu),
        &vk,
        &w.statement,
        &w.streams(),
        PrivacyMode::ZkStructuralZeroSkip,
        profile,
    )
    .unwrap();
    assert!(vk.verify_hiding(&w.statement, &proof, profile));
    *proof.last_mut().unwrap() ^= 1;
    assert!(!vk.verify_hiding(&w.statement, &proof, profile));
}

#[test]
#[ignore = "requires sm_86 CUDA and freshly compiled PTX"]
fn signed_byte_stripes() {
    use spliff_core::field::{ntt16::forward_binary, P60};
    use spliff_prover::stage1::S1_RANK;

    let engine = CudaAmpereEngine::try_new().unwrap();
    let key = vec![[1; 128]; S1_RANK * 2048];
    // A full 64-block stripe, then one more ring. Check sign extension,
    // reuse after empty blocks and zero padding past the final byte.
    let mut digits = vec![0i8; (64 * 2048 + 1) * 64];
    digits[0] = -2;
    *digits.last_mut().unwrap() = 1;
    for privacy in [
        PrivacyMode::ZkConstantTime,
        PrivacyMode::ZkStructuralZeroSkip,
    ] {
        let blocks = engine.radix4_blocks(&key, &digits, privacy).unwrap();
        assert_eq!(blocks.len(), 65);
        assert_eq!(blocks[0], [[P60 - 2; 128]; S1_RANK]);
        assert!(blocks[1..64]
            .iter()
            .all(|block| *block == [[0; 128]; S1_RANK]));
        assert_eq!(blocks[64], [forward_binary(1 << 63); S1_RANK]);
    }
}
