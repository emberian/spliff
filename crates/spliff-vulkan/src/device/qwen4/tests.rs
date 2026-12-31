use super::*;
use spliff_apps::qwen4_full::{CpuBackend, FullBackend};
use spliff_core::P60;
use spliff_prover::FusedTableEngine;

#[test]
#[ignore = "requires Vulkan shaderInt64"]
fn integer_panels_and_cache() {
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    let mut model = &gpu;
    for (cols, n) in [(1, 1), (67, 257), (32, 8193), (2048, 19)] {
        let weights: Vec<_> = (0..cols * n)
            .map(|j| [i16::MIN, i16::MAX, 0, -11, 17, 257][j % 6])
            .collect();
        let x: Vec<_> = (0..cols).map(|i| [i32::MIN, i32::MAX, 1][i % 3]).collect();
        let r: Vec<_> = (0..n)
            .map(|i| E4([P60 - 1, 0, 0x123456789ab * i as u64, 0xaffa_cedd_eadb_eef]))
            .collect();
        let projected: Vec<_> = (0..cols)
            .map(|j| {
                r.iter()
                    .zip(weights.chunks_exact(cols))
                    .fold(E4::ZERO, |acc, (&coin, w)| {
                        acc.add(coin.scale(spliff_core::field::signed60(w[j] as i128)))
                    })
            })
            .collect();
        assert_eq!(gpu.project_i16(&weights, &r).unwrap(), projected);
        for (chunk, w) in weights.chunks(DIM * cols).enumerate() {
            let mut expected = vec![0; w.len() / cols];
            let mut actual = expected.clone();
            let first = chunk * DIM;
            CpuBackend.matvec("m", first, w, &x, &mut expected).unwrap();
            model.matvec("m", first, w, &x, &mut actual).unwrap();
            assert_eq!(actual, expected);
            actual.fill(0);
            assert!(model.cached_matvec("m", first, &x, &mut actual).unwrap());
            assert_eq!(actual, expected);
        }
        // A resident trace keeps the proof queue locked during projection.
        let _trace = gpu.gpu.lock().unwrap();
        assert_eq!(gpu.project_cached_i16("m", 0, cols, &r).unwrap(), projected);
        assert!(matches!(
            gpu.project_cached_i16("missing", 0, cols, &r),
            Err(ProveError::Unsupported)
        ));
    }
    let mut logits = vec![i32::MIN; VOCAB];
    logits[173] = i32::MAX;
    logits[VOCAB - 1] = i32::MAX;
    assert_eq!(model.argmax(&logits).unwrap(), 173);
    assert_eq!(model.argmax(&[i32::MIN, -1, -1]).unwrap(), 1);
    assert_eq!(
        gpu.dominance_raw(&[-3, 0, 1], &[1, 2, 3], 1, 0).unwrap(),
        [2, 2]
    );
    assert!(gpu.dominance_raw(&[0, 0], &[0, 0], 1, 0).is_err());
}

#[test]
#[ignore = "requires Vulkan shaderInt64"]
fn causal_parity() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let mut backend = &engine;
    for delta in [false, true] {
        let (heads, d, qlen, klen, vlen) = if delta {
            (32, 128, 2048, 2048, 4096)
        } else {
            (16, 256, 4096, 512, 512)
        };
        for n in [1, 17, 257] {
            let make = |len, seed: usize| -> Vec<i32> {
                (0..len)
                    .map(|i| {
                        let x = (i + 131 * seed) as u32;
                        let z = x.wrapping_mul(2654435761).rotate_left(7) as i32;
                        if seed % 17 == 0 {
                            z
                        } else {
                            z >> 15
                        }
                    })
                    .collect()
            };
            let query = make(qlen, 1);
            let keys: Vec<_> = (0..n).map(|i| make(klen, i + 2)).collect();
            let values: Vec<_> = (0..n).map(|i| make(vlen, i + 100)).collect();
            let decays: Vec<_> = (0..n).map(|i| make(heads, i + 3)).collect();
            let ids: Vec<_> = (0..n).filter(|i| i % 3 != 1).collect();
            let result = backend
                .causal(Causal {
                    query: &query,
                    keys: &keys,
                    values: &values,
                    mixing: if delta {
                        Mixing::Delta(&decays)
                    } else {
                        Mixing::Attention(&ids)
                    },
                })
                .unwrap()
                .unwrap();
            let mut expected = vec![];
            for h in 0..heads {
                let q = if delta { h % 16 } else { h };
                let k = if delta { q } else { h / 8 };
                let v = if delta { h } else { k };
                let rows: Vec<_> = if delta { (0..n).collect() } else { ids.clone() };
                let mut coeff: Vec<_> = rows
                    .iter()
                    .map(|&j| {
                        let s = fixed::dot(&query[q * d..][..d], &keys[j][k * d..][..d]);
                        if delta {
                            fixed::mul(s, decays[j][h])
                        } else {
                            fixed::round_div(s as i128, 16)
                        }
                    })
                    .collect();
                if !delta {
                    coeff = fixed::softmax(&coeff);
                }
                for i in 0..d {
                    let col: Vec<_> = rows.iter().map(|&j| values[j][v * d + i]).collect();
                    expected.push(fixed::dot(&coeff, &col));
                }
            }
            for (j, (&got, &want)) in result.iter().zip(&expected).enumerate() {
                assert_eq!(got, want, "delta={delta}, n={n}, coordinate {j}");
            }
            assert_eq!(result.len(), 4096);
        }
    }
}
