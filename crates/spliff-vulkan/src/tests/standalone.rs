use super::*;
use spliff_core::{
    field::{signed60, P60},
    SrelBundle, TerminalProfile, Transcript, E4,
};
use spliff_prover::{
    stage1::{FoldedLayout, TensorBin1, BIN1_R},
    ProveError,
};
use spliff_verify::{
    links::fold::{image, visit_v, Layout},
    VerifierKey,
};

const MODE: PrivacyMode = PrivacyMode::ZkConstantTime;
pub(super) struct Inputs(pub(super) usize);

fn row(i: usize) -> [u64; 2] {
    let a = (i % 2) as u64;
    let b = (i % 7 < 4) as u64;
    [2 | (a << 2) | (b << 3) | ((a & b) << 4), a ^ b]
}
impl TableInputStream for Inputs {
    fn total_rows(&self) -> u64 {
        self.0 as u64
    }
    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        for i in 0..n {
            let v = row(start as usize + i)[0];
            public[i] = (v >> 2) as u32 & 1;
            hints[i / 32] |= ((v >> 3) as u32 & 1) << (i % 32);
        }
    }
}
// The verifier binds each table's row count after the packed public bits.
pub(super) fn statement(s: &SrelBundle, rows: &[usize]) -> Vec<u8> {
    let mut stmt = vec![0; rows.iter().sum::<usize>().div_ceil(8)];
    let mut pos = 0;
    for &n in rows {
        for i in 0..n {
            stmt[pos / 8] |= ((i & 1) as u8) << (pos % 8);
            pos += 1;
        }
    }
    stmt.extend_from_slice(b"SPLIFF-APP\x01");
    stmt.extend_from_slice(&(s.name.len() as u32).to_le_bytes());
    stmt.extend_from_slice(s.name.as_bytes());
    stmt.extend_from_slice(&0u64.to_le_bytes());
    for &n in rows {
        stmt.extend_from_slice(&(n as u64).to_le_bytes());
    }
    stmt
}

pub(super) fn instance(n: usize) -> (SrelBundle, Vec<u8>) {
    let t = TableSpec {
        name: "partial".into(),
        num_wires: 65,
        num_hints: 1,
        public_ties: 1,
        onehot_chunks: vec![],
        constraints: vec![
            SparseRow::product(vec![(4, 1)], 2, 3),
            SparseRow::bilinear_product(vec![(4, 1)], vec![(2, 1)], vec![(3, 1)]),
            SparseRow::affine_bit(vec![(2, 1), (3, 1), (4, -2)]),
            SparseRow::affine_bit(vec![(2, 1), (3, 1), (0, 1), (4, -2)]),
            SparseRow::affine_bit(vec![(1, 1), (64, -1), (3, 127), (3, -127)]),
        ],
        forward_schedule: vec![
            Hint {
                dst: 3,
                hint_idx: 0,
            },
            And { dst: 4, a: 2, b: 3 },
            Xor {
                dst: 64,
                a: 2,
                b: 3,
            },
        ],
    };
    let s = SrelBundle {
        name: "partial".into(),
        tables: vec![t],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let stmt = statement(&s, &[n]);
    (s, stmt)
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn resident_partial_columns() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let n = 1057;
    let (mut s, mut stmt) = instance(n);
    let (l, shape) = spliff_verify::b4_folded::layout(&s, n, &stmt).unwrap();
    let fl = FoldedLayout::for_schedule(&s, &l, Some(&shape)).unwrap();
    assert_eq!((fl.k, fl.z_digits), (1024, 1));
    let k = fl.k;
    let mut words = vec![0; 2 * k * 2];
    for i in 0..n {
        words[2 * i..2 * i + 2].copy_from_slice(&row(i));
    }
    let packed = engine.packed_b4(&fl, &words, MODE).unwrap();
    let mut state = engine
        .resident_b4_fold(&s, &fl, &[&Inputs(n)], &stmt, MODE)
        .unwrap();
    assert_eq!(
        state.link_words(0, &[1, 0]).unwrap(),
        words
            .chunks_exact(2)
            .flat_map(|v| [v[1], v[0]])
            .collect::<Vec<_>>()
    );
    assert!(state.b4_images().unwrap() == packed);
    let key = spliff_core::b4::key(2);
    let bit = |i: usize, b: usize| -> i64 {
        if i < n && b < 65 {
            ((row(i)[b / 64] >> (b % 64)) & 1) as i64
        } else {
            0
        }
    };
    let mut tr = Transcript::new(&[7; 32], &[29; 32]);
    let j = TensorBin1::new(&mut tr, fl.log_j).unwrap();
    let (y, g) = state.project(&j).unwrap();
    let alpha: Vec<_> = (0..k)
        .map(|i| std::array::from_fn(|t| ((i + t) % 23) as i16 - 11))
        .collect();
    let z = state.fold(&alpha).unwrap();
    // Exercise the two-block tail and signed Z independently of the
    // commitment and of the prover's inverse/CRT conversion.
    let dots = state.b4_contractions(&z[0]).unwrap();
    assert_eq!(dots.len(), 18 * 2 * spliff_core::B4_RANK);
    for j in [0, 1, 17] {
        for prime in 0..2 {
            let mut want = [B4Ring::default(); 2];
            for block in 0..2 {
                let mut key_ring = key[block * spliff_core::B4_RANK];
                b4::transform(&mut key_ring, true);
                let raw = if prime == 0 { key_ring.p1 } else { key_ring.p2 };
                let response =
                    b4::spectrum(z[0][block * 65..][..65].iter().map(|r| i32::from(r[j])));
                for (d, dst) in want.iter_mut().enumerate() {
                    let split = b4::spectrum(raw.iter().map(|x| {
                        if d == 0 {
                            (x & 32767) as i32
                        } else {
                            (x >> 15) as i32
                        }
                    }));
                    for (acc, x, y, p) in [
                        (&mut dst.p1, &split.p1, &response.p1, B4_P1),
                        (&mut dst.p2, &split.p2, &response.p2, B4_P2),
                    ] {
                        for i in 0..256 {
                            acc[i] = ((u64::from(acc[i]) + u64::from(x[i]) * u64::from(y[i]))
                                % u64::from(p)) as u32;
                        }
                    }
                }
            }
            assert!(dots[j * 2 * spliff_core::B4_RANK + prime] == want);
        }
    }
    for a in [0, 1, 32, 33, 97, k - 1] {
        let expected = image(
            &key,
            (0..512).map(|b| bit(a + k * (b / 256), b % 256) as i16),
        );
        assert_eq!(
            expected,
            &packed[a * expected.len()..(a + 1) * expected.len()]
        );
        let cone = |c: usize| {
            let mut v = Vec::new();
            for p in 0..2 {
                visit_v(&s.tables[0], true, |b| bit(c + p * k, b), |x| v.push(x)).unwrap();
            }
            v
        };
        for b in [0, a / 2, a] {
            let dot: i64 = cone(a).iter().zip(cone(b)).map(|(x, y)| x * y).sum();
            assert_eq!(g[a * (a + 1) / 2 + b], dot as u64);
        }
        for r in [0, 19, BIN1_R - 1] {
            let mut sum = 0;
            for p in 0..2 {
                for b in 0..65 {
                    let i = fl.j_base(0, p) as usize + b;
                    let hi = (r << j.l1) + (i >> (j.l2 + j.l3));
                    let mid = (r << j.l2) + ((i >> j.l3) & ((1 << j.l2) - 1));
                    let lo = (r << j.l3) + (i & ((1 << j.l3) - 1));
                    sum += i32::from(j.s1[hi] * j.s2[mid] * j.b3[lo]) * bit(p * k + a, b) as i32;
                }
            }
            assert_eq!(y[a * BIN1_R + r], sum);
        }
    }
    for p in 0..2 {
        for b in 0..65 {
            let expected = std::array::from_fn(|j| {
                (0..k)
                    .map(|a| bit(p * k + a, b) * i64::from(alpha[a][j]))
                    .sum::<i64>() as i16
            });
            assert_eq!(z[0][p * 65 + b], expected);
        }
    }
    assert!(matches!(
        state.fold(&vec![[127; 18]; k]),
        Err(ProveError::InvalidRow)
    ));
    drop(state);
    stmt[0] ^= 1;
    assert!(matches!(
        engine.resident_b4_fold(&s, &fl, &[&Inputs(n)], &stmt, MODE),
        Err(ProveError::InvalidRow)
    ));
    stmt[0] ^= 1;
    s.tables[0]
        .constraints
        .push(SparseRow::affine_bit(vec![(2, 1), (3, 1), (0, -2)]));
    assert!(matches!(
        engine.resident_b4_fold(&s, &fl, &[&Inputs(n)], &stmt, MODE),
        Err(ProveError::InvalidRow)
    ));
    s.tables[0].constraints.pop();
    // A sum of -255 would alias one in the eight-plane path.
    for terms in [vec![(2, -128)], vec![(2, -128), (2, -127)]] {
        s.tables[0].constraints.push(SparseRow::affine_bit(terms));
        assert!(matches!(
            engine.resident_b4_fold(&s, &fl, &[&Inputs(n)], &stmt, MODE),
            Err(ProveError::InvalidRow)
        ));
        s.tables[0].constraints.pop();
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn tensor_high_coordinate_and_single_plane() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let n = 151;
    let (s, stmt) = instance(n);
    let l = Layout::for_folded(&s, vec![n], &stmt, false).unwrap();
    let mut fl = FoldedLayout::new(&s, &l).unwrap();
    assert_eq!((BIN1_R, fl.k, fl.z_digits), (768, 128, 1));
    // Separate two small physical panels by a full 37-bit virtual stride.
    fl.w_bits_max = 37;
    fl.log_j = 38;
    let mut tr = Transcript::new(&[3; 32], &[5; 32]);
    let j = TensorBin1::new(&mut tr, fl.log_j).unwrap();
    let alpha = vec![std::array::from_fn(|i| if i % 2 == 0 { -127 } else { 127 }); fl.k];
    for mode in [PrivacyMode::default(), MODE] {
        let mut state = engine
            .resident_fold(&s, &fl, &[&Inputs(n)], &stmt, mode)
            .unwrap();
        let words = state.link_words(0, &[1]).unwrap();
        assert_eq!(words[fl.k], row(fl.k)[1]);
        let (y, _) = state.project(&j).unwrap();
        for a in [0, 7, 22, 23, 127] {
            for r in 0..BIN1_R {
                let mut want = 0;
                for p in 0..2 {
                    let i = p * fl.k + a;
                    if i >= n {
                        continue;
                    }
                    for b in [1, 2, 3, 4, 64] {
                        let bit = (row(i)[b / 64] >> (b % 64)) & 1;
                        let outer = (r << j.l1) + (p << (j.l1 - 1));
                        let sign = j.s1[outer] * j.s2[r << j.l2] * j.b3[(r << j.l3) + b];
                        want += i32::from(sign) * bit as i32;
                    }
                }
                assert_eq!(y[a * BIN1_R + r], want);
            }
        }
        let z = state.fold(&alpha).unwrap();
        for (p, live) in [128i16, 23].into_iter().enumerate() {
            assert_eq!(z[0][65 * p + 1], alpha[0].map(|x| x * live));
            assert_eq!(z[0][65 * p + 63], [0; 18]);
        }
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn retained_multi_b4() {
    use spliff_core::srel::{HotwireLinkSpec, Port, WireLink};
    use spliff_prover::stage1::{DigitSource, DigitsHandle, ResidentFold};

    // Fail if W0 is rebuilt from the host, even when the proof would verify.
    // Recursive layers have no retained sources and still use ordinary uploads.
    struct Retained(VulkanRdnaEngine);
    impl FusedTableEngine for Retained {
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn resident_b4_fold<'a>(
            &'a self,
            s: &'a SrelBundle,
            fl: &'a FoldedLayout,
            streams: &[&dyn TableInputStream],
            stmt: &[u8],
            privacy: PrivacyMode,
        ) -> Result<Box<dyn ResidentFold + 'a>, ProveError> {
            let state = self.0.resident_b4_fold(s, fl, streams, stmt, privacy).unwrap();
            assert!(state.supports_b4_w0());
            Ok(state)
        }
        fn resident_digits(
            &self,
            source: DigitSource<'_>,
            width: usize,
            privacy: PrivacyMode,
        ) -> Result<Box<dyn DigitsHandle + '_>, ProveError> {
            assert!(!source.narrow, "multi-table W0 retention declined");
            self.0.resident_digits(source, width, privacy)
        }
        fn prove_table_fused(
            &self,
            _: u16,
            _: &TableSpec,
            _: &dyn TableInputStream,
            _: &[u8; 32],
            _: PrivacyMode,
        ) -> FoldedTableState {
            unreachable!()
        }
    }

    let engine = Retained(VulkanRdnaEngine::try_new().unwrap());
    let rows = [17, 65, 65];
    let (mut s, _) = instance(rows[0]);
    for width in [513, 129] {
        let mut t = s.tables[0].clone();
        t.num_wires = width;
        t.forward_schedule
            .extend((65..width).map(|dst| Not { dst, a: 0 }));
        s.tables.push(t);
    }
    // Public Copy extents must cover each table through its final row.
    s.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        bindings: vec![
            WireLink::Copy(Port(0, 16, 2), Port(1, 64, 2), 1),
            WireLink::Copy(Port(2, 64, 2), Port(1, 64, 2), 1),
        ],
        virtual_reads: vec![],
    });
    let stmt = statement(&s, &rows);
    let vk = VerifierKey::from_srel(s);
    let profile = TerminalProfile::CompactZk;
    let inputs = rows.map(Inputs);
    let mut receipt = spliff_prover::prove_b4_standalone_with_engine(
        &engine,
        &vk,
        &stmt,
        &[&inputs[0], &inputs[1], &inputs[2]],
        PrivacyMode::ZkStructuralZeroSkip,
        profile,
    )
    .unwrap();
    assert!(vk.verify_hiding(&stmt, &receipt, profile));
    let middle = receipt.len() / 2;
    receipt[middle] ^= 1;
    assert!(!vk.verify_hiding(&stmt, &receipt, profile));
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn wide_multi_table_fold() {
    // 64 panels of the first table exceed the entire arena as i16 Z.
    // The second table changes the pitch and ends in a partial panel.
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let (mut s, _) = instance(8192);
    s.tables.push(s.tables[0].clone());
    let stmt = statement(&s, &[8192, 129]);
    for (t, width) in s.tables.iter_mut().zip([102724, 33025]) {
        t.num_wires = width;
        t.forward_schedule
            .extend((65..width).map(|dst| Not { dst, a: 0 }));
    }
    let layout = Layout::for_folded(&s, vec![8192, 129], &stmt, false).unwrap();
    let fl = FoldedLayout::new(&s, &layout).unwrap();
    let mut state = engine
        .resident_fold(
            &s,
            &fl,
            &[&Inputs(8192), &Inputs(129)],
            &stmt,
            PrivacyMode::ZkStructuralZeroSkip,
        )
        .unwrap();
    let alpha = [1i16; 18];
    let z = state.fold(&vec![alpha; fl.k]).unwrap();
    for (t, rows) in z.iter().enumerate() {
        let width = s.tables[t].num_wires as usize;
        assert_eq!(rows.len(), fl.p_cnt[t] * width);
        for (p, panel) in rows.chunks_exact(width).enumerate() {
            let live = (fl.n[t] - p * fl.k).min(fl.k) as i16;
            assert_eq!(panel[1], [live; 18]);
            assert_eq!(panel[width - 1], [live; 18]);
        }
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn resident_pm60_full_block() {
    use spliff_prover::stage1::{S1_BLOCK, S1_RANK};
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let (mut s, stmt) = instance(32);
    let t = &mut s.tables[0];
    t.num_wires = (S1_BLOCK * 64) as u32;
    t.forward_schedule
        .extend((65..t.num_wires).map(|dst| Not { dst, a: 0 }));
    let l = Layout::for_folded(&s, vec![32], &stmt, false).unwrap();
    let fl = FoldedLayout::new(&s, &l).unwrap();
    let mut state = engine
        .resident_fold(&s, &fl, &[&Inputs(32)], &stmt, PrivacyMode::default())
        .unwrap();
    let key: Vec<[u64; 64]> = (0..S1_RANK * S1_BLOCK)
        .map(|i| std::array::from_fn(|j| elem(i * 64 + j).0[0]))
        .collect();
    let images = state.images(&key).unwrap();
    // Check both 256-product chunks against negacyclic schoolbook multiplication.
    let mut want = [0i128; 64];
    for (i, ring) in key[..S1_BLOCK].iter().enumerate() {
        let bits = if i == 0 { row(0)[0] } else { u64::MAX };
        for b in 0..64 {
            if (bits >> b) & 1 != 0 {
                for (j, &v) in ring.iter().enumerate() {
                    let x = i128::from(v);
                    want[(b + j) % 64] += if b + j < 64 { x } else { -x };
                }
            }
        }
    }
    assert_eq!(
        images[0][0],
        want.map(|x| x.rem_euclid(i128::from(P60)) as u64)
    );
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn resident_pm60_receipt() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let (s, stmt) = instance(151);
    let l = Layout::for_folded(&s, vec![151], &stmt, false).unwrap();
    let fl = FoldedLayout::new(&s, &l).unwrap();
    let mut state = engine
        .resident_fold(&s, &fl, &[&Inputs(151)], &stmt, MODE)
        .unwrap();
    let mut key =
        vec![[0u64; 64]; spliff_prover::stage1::S1_BLOCK * spliff_prover::stage1::S1_RANK];
    key[0][63] = P60 - 1;
    key[1][0] = 1;
    let images = state.images(&key).unwrap();
    for (i, r) in images[0][..fl.k].iter().enumerate() {
        let [bits, x] = row(i);
        let mut want = [0; 64];
        for j in 1..64 {
            want[j - 1] = (bits >> j) & 1;
        }
        want[0] += x;
        assert_eq!(*r, want);
    }
    drop(state);
    let mut sparse = engine
        .resident_fold(
            &s,
            &fl,
            &[&Inputs(151)],
            &stmt,
            PrivacyMode::ZkStructuralZeroSkip,
        )
        .unwrap();
    assert_eq!(sparse.images(&key).unwrap(), images);
    drop(sparse);
    let vk = VerifierKey::from_srel(s);
    let proof = spliff_prover::folded::prove_folded_standalone_with_engine(
        Some(&engine),
        &vk,
        &stmt,
        &[&Inputs(151)],
        MODE,
        TerminalProfile::ZeroAbortZk,
    )
    .unwrap();
    assert!(vk.verify_hiding(&stmt, &proof, TerminalProfile::ZeroAbortZk));
}

fn elem(i: usize) -> E4 {
    E4(std::array::from_fn(|j| {
        ((4 * i + j + 1) as u64).wrapping_mul(0x9e3779b97f4a7c15) % P60
    }))
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn signed_byte_commitments() {
    use spliff_verify::pcs::{PcsKey, PCS_BLOCK};
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let key = PcsKey::universal();
    // Reuse a full stripe, then overwrite the first tile with a mostly
    // zero block. The final seven rings exercise device padding.
    let mut bytes = vec![0i8; (64 * PCS_BLOCK + 7) * 64];
    for (i, d) in bytes.iter_mut().enumerate() {
        *d = ((i * 31 + i / 64) % 4) as i8 - 2;
    }
    bytes[64 * PCS_BLOCK * 64..].fill(0);
    *bytes.last_mut().unwrap() = -1;
    for mode in [MODE, PrivacyMode::ZkStructuralZeroSkip] {
        let got = engine
            .radix4_blocks(key.prepared_freqs(), &bytes, mode)
            .unwrap();
        assert_eq!(got.len(), 65);
        for block in [0, 15, 16, 63, 64] {
            let mut slots = vec![[0; 64]; PCS_BLOCK];
            for (row, input) in slots
                .iter_mut()
                .zip(bytes[block * PCS_BLOCK * 64..].chunks_exact(64))
            {
                *row = std::array::from_fn(|i| signed60(input[i].into()));
                spliff_core::field::transform_ring60(row, false);
            }
            assert_eq!(
                got[block].map(PcsKey::finish_frequency_dot),
                key.commit_block_coeff_dense(&slots)
            );
        }
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn signed_pcs_stripes_and_detached_w0() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let dense = check_pcs_stripes(&engine, MODE);
    let sparse = check_pcs_stripes(&engine, PrivacyMode::ZkStructuralZeroSkip);
    assert!(
        dense == sparse,
        "PCS spectra differ before the inverse transform"
    );
}

fn check_pcs_stripes(
    engine: &VulkanRdnaEngine,
    mode: PrivacyMode,
) -> Vec<spliff_prover::stage1::BlockSpectrum> {
    use spliff_prover::stage1::W0Source;
    use spliff_verify::pcs::{PcsKey, PCS_BLOCK};
    let key = PcsKey::universal();
    let mut cache = crate::w0::Cache::default();
    let mut spectra = Vec::new();
    // Four 32 MiB spectrum tiles followed by a short stripe that
    // must reuse both the key and the same frequency indexing.
    const STRIPE: usize = 64 * PCS_BLOCK;
    let weights = std::array::from_fn(elem);
    let digit = |i: usize, j: usize| match i % 5 {
        // Reuse a populated tile with an empty block, then test a lone high digit.
        _ if i / PCS_BLOCK == 16 => 0,
        _ if i == STRIPE => i16::from(j == 63),
        0 => i16::MIN,
        1 => i16::MAX,
        2 => 0,
        _ => (i * 37 + j * 1777) as i16,
    };
    {
        let mut gpu = device::Lease::new(&engine.gpu, mode).unwrap();
        for (source, len) in [(W0Source::C, STRIPE + 1), (W0Source::Z, 127)] {
            cache.select(source, len);
            for first in (0..len).step_by(STRIPE) {
                let n = STRIPE.min((len - first).next_multiple_of(PCS_BLOCK));
                let data: Vec<[i16; 64]> = (first..first + n)
                    .map(|i| std::array::from_fn(|j| if i < len { digit(i, j) } else { 0 }))
                    .collect();
                let got = cache
                    .batch(&mut gpu, (first == 0).then(|| key.prepared_freqs()), &data)
                    .unwrap();
                let start = spectra.len();
                spectra.extend(got);
                // Check the dense result against the CPU once per stripe.
                if mode != MODE {
                    continue;
                }
                let slots: Vec<_> = data
                    .iter()
                    .map(|v| {
                        let mut r = v.map(|d| signed60(d.into()));
                        spliff_core::field::transform_ring60(&mut r, false);
                        r
                    })
                    .collect();
                let failures: Vec<_> = slots
                    .chunks_exact(PCS_BLOCK)
                    .enumerate()
                    .filter_map(|(block, chunk)| {
                        let actual = spectra[start + block].map(PcsKey::finish_frequency_dot);
                        let reference = key.commit_block_coeff_dense(chunk);
                        (actual != reference).then_some(block)
                    })
                    .collect();
                assert!(
                    failures.is_empty(),
                    "PCS stripe {first}, mismatched blocks {failures:?}"
                );
            }
        }
    }
    let pending = cache.detach(engine, mode).unwrap();
    let result = pending.contract(&weights).unwrap();
    for (out, len) in [(result.c, STRIPE + 1), (result.z, 127)] {
        assert_eq!(out.len(), len);
        for (i, v) in out.iter().enumerate() {
            let expected = weights.iter().enumerate().fold(E4::ZERO, |s, (j, w)| {
                s.add(w.scale(signed60(digit(i, j).into())))
            });
            assert_eq!(*v, expected, "ring {i}");
        }
    }
    spectra
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn resident_checks_selectors_with_and_without_partial_panels() {
    use spliff_core::OneHotChunkSpec;

    let engine = VulkanRdnaEngine::try_new().unwrap();
    for n in [256, 257] {
        let (mut s, stmt) = instance(n);
        let t = &mut s.tables[0];
        t.constraints.clear();
        t.forward_schedule.push(Not { dst: 5, a: 4 });
        t.onehot_chunks.push(OneHotChunkSpec {
            base_wire: 4,
            log_width: 1,
        });
        let l = Layout::for_folded(&s, vec![n], &stmt, false).unwrap();
        let fl = FoldedLayout::new(&s, &l).unwrap();
        drop(
            engine
                .resident_fold(&s, &fl, &[&Inputs(n)], &stmt, MODE)
                .unwrap(),
        );
        // Duplicate both bits instead of complementing the first one.
        s.tables[0]
            .forward_schedule
            .push(Xor { dst: 5, a: 4, b: 0 });
        assert!(matches!(
            engine.resident_fold(&s, &fl, &[&Inputs(n)], &stmt, MODE),
            Err(ProveError::InvalidRow)
        ));
    }
}
