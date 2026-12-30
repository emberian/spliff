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

// B4_RANK = 5 compact_stage1 panel transcripts for 35-row inputs (K=128).
// Each state's folded B4 commitment is independently verified against b4::key.
#[test]
fn direct_transcripts_match_ampere() {
    use CompactHash::*;
    let gpu = MetalAmxEngine::new();
    for (hash, digest) in [
        (
            Sha256,
            [
                165, 119, 120, 81, 63, 166, 192, 133, 186, 135, 211, 123, 45, 164, 46, 246, 238,
                117, 222, 193, 99, 228, 234, 165, 192, 202, 43, 5, 174, 227, 49, 112,
            ],
        ),
        (
            Blake3,
            [
                184, 180, 101, 100, 1, 49, 123, 68, 141, 71, 47, 81, 165, 166, 150, 251, 168, 105,
                252, 102, 50, 62, 146, 95, 91, 237, 130, 46, 247, 36, 165, 226,
            ],
        ),
        (
            Simon128,
            [
                229, 190, 173, 164, 216, 184, 33, 97, 236, 205, 111, 38, 59, 87, 242, 138, 163,
                175, 185, 237, 62, 203, 82, 222, 110, 88, 14, 236, 67, 143, 236, 236,
            ],
        ),
        (
            Keccak,
            [
                17, 243, 28, 51, 30, 29, 24, 230, 226, 157, 89, 182, 26, 251, 29, 186, 34, 83, 38,
                191, 211, 196, 36, 211, 250, 147, 65, 64, 241, 17, 56, 53,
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

// Captured with B4_RANK = 5 across 8 panels (3072 rows, all 238 rings, 1024 columns).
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
            81, 162, 6, 47, 35, 141, 221, 126, 10, 103, 96, 77, 204, 158, 210, 41, 177, 43, 35,
            199, 190, 139, 126, 30, 128, 108, 84, 9, 41, 101, 243, 69
        ]
    );
}
