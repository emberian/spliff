use super::*;

#[test]
fn compact_hash_kats() {
    use CompactHash::*;
    let engine = MetalAmxEngine::try_new().unwrap();
    let mut block = vec![
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    block.resize(24, 0);
    let mut abc = block.clone();
    abc[8] = 0x61626380;
    abc[23] = 24;
    for (hash, row, answer) in [
        (
            Sha256,
            abc,
            vec![
                0xba7816bf, 0x8f01cfea, 0x414140de, 0x5dae2223, 0xb00361a3, 0x96177a9c, 0xb410ff61,
                0xf20015ad,
            ],
        ),
        (
            Blake3,
            block,
            vec![
                0x7669004d, 0x96866a63, 0x30a609d9, 0xad1a08a4, 0xf8507c4d, 0x04eefd1a, 0x50f00b02,
                0x556aab86,
            ],
        ),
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
        let mut out = vec![0; answer.len()];
        let got = engine
            .compact(hash, &row, &[1; 32], Some(&mut out))
            .unwrap();
        assert_eq!(out, answer, "{hash:?}");
        let key = spliff_core::b4::BlockKey::new(got.folded_z.len().div_ceil(256));
        spliff_prover::bridge::Bridge::checked(&key, &got).unwrap();
        assert!(got.folded_z[hash.dimensions().0..].iter().all(|&x| x == 0));
        assert!(engine.compact_stage1(hash, &row[1..], &[1; 32]).is_err());
    }
}

#[test]
fn emitted_tables_match_scalar() {
    use spliff_core::SrelBundle;
    struct Planes(u64);
    impl TableInputStream for Planes {
        fn total_rows(&self) -> u64 {
            self.0
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            for row in 0..n {
                let word = |i: u32| {
                    (start as u32 + row as u32 + 1)
                        .wrapping_mul(0x9e3779b9u32.wrapping_add(i))
                        .rotate_left(i % 31)
                };
                for i in 0..8 {
                    p[row * 8 + i] = word(i as u32);
                }
                for i in 0..768 {
                    h[i * n.div_ceil(32) + row / 32] |=
                        ((word(8 + i as u32 / 32) >> (i % 32)) & 1) << (row % 32);
                }
            }
        }
    }
    let gpu = MetalAmxEngine::new();
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../srel");
    let mut paths = vec![(base.join("sha256.srel"), 2), (base.join("blake3.srel"), 3)];
    if let Some(path) = std::env::var_os("SPLIFF_METAL_LEGACY_SHA") {
        paths.push((path.into(), 1));
    }
    for (path, profile) in paths {
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let mut bundle = SrelBundle::decode(&bytes).unwrap();
        let t = &mut bundle.tables[0];
        let kind = crate::plan::compiled(t);
        eprintln!("{} compiled profile {kind}", path.display());
        assert_eq!(kind, profile);
        // Both weighted writers must survive a full eight-panel launch
        // and a short panel. Preserve the optional historical smoke test.
        let pack = spliff_core::b4::layout(t.num_wires as usize).unwrap().0;
        let rows = if kind == 1 { 37 } else { 1024 * pack + 37 };
        let planes = Planes(rows as u64);
        let run = |e: &dyn FusedTableEngine| {
            e.prove_table_fused(0, t, &planes, &[29; 32], PrivacyMode::ZkConstantTime)
        };
        let expected = run(&spliff_cpu::CpuEngine::scalar());
        let got = run(&gpu);
        assert_eq!(got.num_panels, if kind == 1 { 1 } else { 9 });
        assert_eq!(got.folded_z.len(), expected.folded_z.len());
        if let Some(i) = got
            .folded_z
            .iter()
            .zip(&expected.folded_z)
            .position(|(a, b)| a != b)
        {
            panic!("profile {kind} fold mismatch at {i}");
        }
        assert!(got.folded_b4_cm == expected.folded_b4_cm);
        assert_eq!(
            got.panel_commitments_digest,
            expected.panel_commitments_digest
        );
        t.forward_schedule.pop();
        assert_eq!(crate::plan::compiled(t), 0);
    }
}

fn verify_folded_b4(state: &FoldedTableState) {
    use spliff_core::{
        b4::{key, transform, PRIMES},
        field::B4_RANK,
        B4Ring,
    };
    assert_eq!(state.folded_b4_cm.len(), B4_RANK);
    let mut check = [B4Ring::default(); B4_RANK];
    let key = key(state.folded_z.len().div_ceil(256));
    for (block, keys) in state.folded_z.chunks(256).zip(key.chunks_exact(B4_RANK)) {
        let mut values = B4Ring::default();
        for (i, &x) in block.iter().enumerate() {
            values.p1[i] = i64::from(x).rem_euclid(i64::from(PRIMES[0])) as u32;
            values.p2[i] = i64::from(x).rem_euclid(i64::from(PRIMES[1])) as u32;
        }
        transform(&mut values, false);
        for (out, k) in check.iter_mut().zip(keys) {
            for (dst, a, b, p) in [
                (&mut out.p1, &values.p1, &k.p1, PRIMES[0]),
                (&mut out.p2, &values.p2, &k.p2, PRIMES[1]),
            ] {
                for i in 0..256 {
                    dst[i] = ((u64::from(dst[i]) + u64::from(a[i]) * u64::from(b[i]))
                        % u64::from(p)) as u32;
                }
            }
        }
    }
    assert!(state.folded_b4_cm == check);
}

// Rank-six vectors from the shared compact writer and CPU panel binding (K=128).
// Each state's folded B4 commitment is independently verified against b4::key.
#[test]
fn direct_transcripts_match_cpu_reference() {
    use CompactHash::*;
    let gpu = MetalAmxEngine::new();
    for (hash, digest) in [
        (
            Sha256,
            [
                197, 166, 207, 15, 213, 199, 28, 190, 101, 224, 169, 180, 23, 40, 62, 252, 100,
                216, 132, 190, 157, 200, 179, 200, 50, 94, 71, 176, 236, 37, 82, 108,
            ],
        ),
        (
            Blake3,
            [
                73, 254, 171, 25, 235, 208, 255, 128, 180, 133, 80, 158, 163, 6, 169, 195, 208,
                166, 24, 94, 43, 169, 114, 24, 217, 88, 192, 222, 169, 134, 95, 199,
            ],
        ),
        (
            Simon128,
            [
                243, 205, 89, 25, 21, 180, 47, 63, 152, 79, 69, 167, 120, 55, 237, 57, 34, 218, 14,
                74, 26, 21, 30, 166, 211, 236, 191, 54, 17, 97, 60, 143,
            ],
        ),
        (
            Keccak,
            [
                52, 194, 89, 223, 114, 55, 48, 121, 69, 242, 76, 9, 161, 29, 66, 39, 19, 107, 43,
                39, 125, 84, 147, 52, 143, 250, 205, 46, 233, 92, 226, 234,
            ],
        ),
    ] {
        let input = (0..35 * hash.input_words())
            .map(|i| {
                (i as u32 + 1)
                    .wrapping_mul(0x9e3779b9)
                    .rotate_left((i % 31) as u32)
            })
            .collect::<Vec<_>>();
        let state = gpu.compact_stage1(hash, &input, &[7; 32]).unwrap();
        verify_folded_b4(&state);
        assert_eq!(state.panel_commitments_digest, digest, "{hash:?}");
    }
}

// CPU reference across eight panels (3072 rows, 238 rings, 1024 columns).
#[test]
fn compact_sha_eight_panel_transcript() {
    let input: Vec<_> = (0..3072 * CompactHash::Sha256.input_words())
        .map(|i| {
            (i as u32 + 1)
                .wrapping_mul(0x9e3779b9)
                .rotate_left((i % 31) as u32)
        })
        .collect();
    let state = MetalAmxEngine::new()
        .compact_stage1(CompactHash::Sha256, &input, &[7; 32])
        .unwrap();
    assert_eq!(state.num_panels, 8);
    verify_folded_b4(&state);
    assert_eq!(
        state.panel_commitments_digest,
        [
            254, 53, 162, 185, 140, 138, 2, 31, 162, 50, 0, 103, 5, 141, 201, 237, 203, 33, 108,
            210, 131, 155, 207, 117, 57, 181, 117, 47, 91, 207, 77, 163
        ]
    );
}
