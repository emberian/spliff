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
struct Inputs(usize);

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
fn instance(n: usize) -> (SrelBundle, Vec<u8>) {
    let t = TableSpec {
        name: "partial".into(),
        num_wires: 65,
        num_hints: 1,
        public_ties: 1,
        onehot_chunks: vec![],
        constraints: vec![
            SparseRow::product(vec![(4, 1)], 2, 3),
            SparseRow::bilinear_product(vec![(4, 1)], vec![(2, 1)], vec![(3, 1)]),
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
    let mut stmt = vec![0; n.div_ceil(8)];
    for i in 0..n {
        stmt[i / 8] |= ((i & 1) as u8) << (i % 8);
    }
    (
        SrelBundle {
            name: "partial".into(),
            tables: vec![t],
            shout_roms: vec![],
            twist_memories: vec![],
            hotwire: None,
        },
        stmt,
    )
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn resident_partial_columns() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let n = 1057;
    let (mut s, mut stmt) = instance(n);
    let (l, shape) = spliff_verify::b4_folded::layout(&s, n, &stmt).unwrap();
    let fl = FoldedLayout::for_schedule(&s, &l, Some(&shape)).unwrap();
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
        .push(SparseRow::affine_bit(vec![(2, -128)]));
    assert!(matches!(
        engine.resident_b4_fold(&s, &fl, &[&Inputs(n)], &stmt, MODE),
        Err(ProveError::InvalidRow)
    ));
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
    assert!(vk.verify(&stmt, &proof));
}

fn elem(i: usize) -> E4 {
    E4(std::array::from_fn(|j| {
        ((4 * i + j + 1) as u64).wrapping_mul(0x9e3779b97f4a7c15) % P60
    }))
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn range_layers_and_swapped_quadratic() {
    use spliff_verify::b4_folded::{interpolate, join, mix};
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let pole = elem(41);
    let digits: Vec<_> = (0..16384).map(|i| (i * 6197) as i16).collect();
    let counts: Vec<_> = (0..4096).map(|i| i % 13).collect();
    let start = 4096;
    let mut tree = engine.b4_range_tree(&digits, start, &counts, pole).unwrap();
    let mut layers = vec![digits
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let j = i.wrapping_sub(start);
            let (n, d) = if j < counts.len() {
                (-counts[j], j as i64 - 2048)
            } else {
                (1, i64::from(v))
            };
            [
                E4::from_scalar(signed60(n.into())),
                pole.add(E4::from_scalar(signed60(d.into()))),
            ]
        })
        .collect::<Vec<_>>()];
    while layers.last().unwrap().len() > 2 {
        let next = layers
            .last()
            .unwrap()
            .chunks_exact(2)
            .map(|v| join(v[0], v[1]))
            .collect();
        layers.push(next);
    }
    for (depth, layer) in layers.into_iter().rev().enumerate() {
        tree.layer(depth).unwrap();
        let mut current: Vec<_> = layer.chunks_exact(2).map(|v| [v[0], v[1]]).collect();
        while current.len() > 512 {
            let n = current.len() / 2;
            let low: Vec<_> = (0..64).map(elem).collect();
            let high: Vec<_> = (0..n / 64).map(|i| elem(97 + i)).collect();
            let m = elem(n);
            for swap in [false, true] {
                let mut expected = [E4::ZERO; 2];
                for (i, pair) in current.chunks_exact(2).enumerate() {
                    let w = low[i % 64].mul(high[i / 64]);
                    let a = pair[usize::from(swap)];
                    let b = pair[usize::from(!swap)];
                    let delta: [[E4; 2]; 2] =
                        std::array::from_fn(|k| std::array::from_fn(|l| b[k][l].sub(a[k][l])));
                    for (dst, v) in expected.iter_mut().zip([a, delta]) {
                        *dst = dst.add(w.mul(mix(join(v[0], v[1]), m)));
                    }
                }
                assert_eq!(
                    tree.quadratic(&low, &high, m, swap).unwrap(),
                    expected,
                    "depth {depth}, n {n}"
                );
            }
            let x = elem(n + 1);
            tree.bind(x).unwrap();
            current = current
                .chunks_exact(2)
                .map(|v| std::array::from_fn(|k| interpolate(v[0][k], v[1][k], x)))
                .collect();
        }
        assert!(current == tree.pairs().unwrap(), "depth {depth}");
    }
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn signed_pcs_stripes_and_detached_w0() {
    use spliff_prover::stage1::W0Source;
    use spliff_verify::pcs::PcsKey;
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let key = PcsKey::universal();
    let mut cache = crate::w0::Cache::default();
    // A complete 128 MiB spectrum, followed by a short stripe that
    // must reuse both the key and the same frequency indexing.
    const STRIPE: usize = 64 * 2048;
    let weights = std::array::from_fn(elem);
    let digit = |i: usize, j: usize| match i % 5 {
        0 => i16::MIN,
        1 => i16::MAX,
        _ => (i * 37 + j * 1777) as i16,
    };
    {
        let gpu = device::Lease::new(&engine.gpu).unwrap();
        for (source, len) in [(W0Source::C, STRIPE + 1), (W0Source::Z, 127)] {
            cache.select(source, len);
            for first in (0..len).step_by(STRIPE) {
                let n = STRIPE.min((len - first).next_multiple_of(2048));
                let data: Vec<[i16; 64]> = (first..first + n)
                    .map(|i| std::array::from_fn(|j| if i < len { digit(i, j) } else { 0 }))
                    .collect();
                let got = cache
                    .batch(&gpu, (first == 0).then(|| key.prepared_freqs()), &data)
                    .unwrap();
                let slots: Vec<_> = data
                    .iter()
                    .map(|v| {
                        let mut r = v.map(|d| signed60(d.into()));
                        spliff_core::field::transform_ring60(&mut r, false);
                        r
                    })
                    .collect();
                let failures: Vec<_> = slots
                    .chunks_exact(2048)
                    .enumerate()
                    .filter_map(|(block, chunk)| {
                        let actual = got[block].map(PcsKey::finish_frequency_dot);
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
    let pending = cache.detach(&engine).unwrap();
    // Force descriptor reuse between retention and the delayed challenge.
    drop(
        engine
            .b4_range_tree(&[0; 16384], 0, &[0; 4096], elem(9))
            .unwrap(),
    );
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
}
