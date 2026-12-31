use super::*;
use spliff_core::{field::signed60, P60};
use spliff_prover::FusedTableEngine;

fn reference(weights: &[i16], r: &[E4]) -> Vec<E4> {
    let cols = weights.len() / r.len();
    (0..cols)
        .map(|j| {
            E4(std::array::from_fn(|l| {
                signed60(
                    r.iter()
                        .enumerate()
                        .map(|(i, c)| i128::from(weights[i * cols + j]) * i128::from(c.0[l]))
                        .sum(),
                )
            }))
        })
        .collect()
}

#[test]
fn project_i16_matches_i128() {
    let gpu = MetalAmxEngine::new();
    for (cols, rows) in [(1, 1), (67, 257), (DIM, 8), (9, PANEL + 3), (3, VOCAB)] {
        let w: Vec<_> = (0..cols * rows)
            .map(|i| match i % cols {
                0 => i16::MIN,
                1 => i16::MAX,
                2 => -1,
                _ => (i * 173) as i16,
            })
            .collect();
        let r: Vec<_> = (0..rows)
            .map(|i| {
                E4([
                    P60 - 1,
                    0,
                    0x0aff_ffff_ffff_ffff,
                    (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) % P60,
                ])
            })
            .collect();
        assert_eq!(
            gpu.project_i16(&w, &r).unwrap(),
            reference(&w, &r),
            "{cols}x{rows}"
        );
    }
    for (w, r) in [
        (&[][..], &[E4::ONE][..]),
        (&[1][..], &[][..]),
        (&[1], &[E4::ONE; 2]),
        (&[0; DIM + 1], &[E4::ZERO]),
    ] {
        assert!(matches!(gpu.project_i16(w, r), Err(ProveError::Layout)));
    }
}

#[test]
fn project_cached_i16_reuses_forward_panel() {
    let gpu = MetalAmxEngine::new();
    let (name, first, cols, rows) = ("expert", 8192, 67, 257);
    let mut w: Vec<_> = (0..cols * rows).map(|i| (i * 38777) as i16).collect();
    let x: Vec<_> = (0..cols)
        .map(|i| [i32::MIN, i32::MAX, 0, -1, i as i32][i % 5])
        .collect();
    let expected: Vec<i64> = w
        .chunks_exact(cols)
        .map(|row| {
            row.iter()
                .zip(&x)
                .map(|(&a, &b)| i64::from(a) * i64::from(b))
                .sum()
        })
        .collect();
    let r: Vec<_> = (0..rows)
        .map(|i| E4([P60 - 1, i as u64, 1 << 34, P60 / 3]))
        .collect();
    let projected = reference(&w, &r);
    let next = vec![E4::ONE; rows];
    let second = reference(&w, &next);
    let mut raw = vec![-1; rows];
    assert!(!gpu.matvec_i16(name, first, None, &x, &mut raw).unwrap());
    assert_eq!(raw, vec![-1; rows]);
    gpu.matvec_i16(name, first, Some(&w), &x, &mut raw).unwrap();
    assert_eq!(raw, expected);
    w.fill(0);
    raw.fill(0);
    assert!(gpu.matvec_i16(name, first, None, &x, &mut raw).unwrap());
    assert_eq!(raw, expected);
    let key = (name.to_owned(), first, cols, rows);
    let original = gpu.matrix(&key).unwrap().unwrap();
    assert_eq!(
        gpu.project_cached_i16(name, first, cols, &r).unwrap(),
        projected
    );
    assert_eq!(
        gpu.project_cached_i16(name, first, cols, &next).unwrap(),
        second
    );
    assert!(Arc::ptr_eq(&original, &gpu.matrix(&key).unwrap().unwrap()));
    for (n, f, c, h) in [
        ("other", first, cols, rows),
        (name, 0, cols, rows),
        (name, first, cols + 1, rows),
        (name, first, cols, rows - 1),
    ] {
        assert!(matches!(
            gpu.project_cached_i16(n, f, c, &r[..h]),
            Err(ProveError::Unsupported)
        ));
    }
    gpu.matvec_i16(name, first, Some(&w), &x, &mut raw).unwrap();
    assert_eq!(
        gpu.project_cached_i16(name, first, cols, &r).unwrap(),
        vec![E4::ZERO; cols]
    );
}

#[cfg(feature = "spliff-apps")]
#[test]
fn project_cached_i16_from_full_backend() {
    use spliff_apps::qwen4_full::FullBackend;
    let gpu = MetalAmxEngine::new();
    let mut backend = &gpu;
    let w = [1, -2, 3, 4, -5, 6];
    let mut out = [0; 2];
    backend.matvec("head", 0, &w, &[7, 8, 9], &mut out).unwrap();
    assert_eq!(out, [18, 42]);
    assert!(backend
        .cached_matvec("head", 0, &[1, 2, 3], &mut out)
        .unwrap());
    assert_eq!(out, [6, 12]);
    let r = [E4::ONE, E4::from_scalar(2)];
    assert_eq!(
        gpu.project_cached_i16("head", 0, 3, &r).unwrap(),
        reference(&w, &r)
    );
}

#[test]
fn dominance_raw_matches_rounding_and_first_maximum() {
    let gpu = MetalAmxEngine::new();
    let winner = 123_456;
    let shifts: Vec<_> = (0..VOCAB).map(|i| (i % 25) as u8).collect();
    let score = i32::MAX;
    let mut raw = Vec::with_capacity(VOCAB);
    let mut expected = Vec::with_capacity(VOCAB - 1);
    for (i, &shift) in shifts.iter().enumerate() {
        let step = 1i64 << shift;
        if i == winner {
            raw.push(i64::from(score) * step);
            continue;
        }
        let max_score = i64::from(score) - i64::from(i < winner);
        let margin = (i as i64 * 987654321) % 1_000_000_007;
        raw.push(max_score * step + (step - 1) / 2 - margin);
        expected.push(margin);
    }
    assert_eq!(
        gpu.dominance_raw(&raw, &shifts, winner, score).unwrap(),
        expected
    );
    assert_eq!(
        gpu.dominance_raw(&[-7, -4, -3], &[1; 3], 1, -2).unwrap(),
        [2, 0]
    );
    assert_eq!(gpu.dominance_raw(&[0, 0], &[0; 2], 0, 0).unwrap(), [0]);
    for (raw, shifts, winner, score) in [
        ([0, 0], [0, 0], 1, 0),
        ([0, 0], [0, 25], 0, 0),
        ([0, i64::MIN], [0, 24], 0, 1),
        ([0, i64::MAX], [0, 24], 0, i32::MIN),
        ([0, 0], [0, 0], 2, 0),
    ] {
        assert!(
            matches!(
                gpu.dominance_raw(&raw, &shifts, winner, score),
                Err(ProveError::InvalidRow)
            ),
            "raw={raw:?} shifts={shifts:?} winner={winner} score={score}"
        );
    }
}

#[cfg(feature = "spliff-apps")]
#[test]
fn argmax_signed_order_and_first_tie() {
    use spliff_apps::qwen4_full::FullBackend;
    let engine = MetalAmxEngine::new();
    let mut gpu = &engine;
    for n in [1, 1023, 1024, 1025, VOCAB] {
        let mut scores = vec![i32::MIN; n];
        assert_eq!(gpu.argmax(&scores).unwrap(), 0);
        scores[n - 1] = -1;
        assert_eq!(gpu.argmax(&scores).unwrap(), (n - 1) as u32);
        scores[n - 1] = i32::MAX;
        scores[n / 3] = i32::MAX;
        assert_eq!(gpu.argmax(&scores).unwrap(), (n / 3) as u32);
    }
    assert!(gpu.argmax(&[]).is_err());
    assert!(gpu.argmax(&vec![0; VOCAB + 1]).is_err());
}

#[cfg(feature = "spliff-apps")]
#[test]
fn causal_matches_integer_graph() {
    use spliff_apps::qwen4_full::{fixed, Causal, FullBackend, Mixing};
    let engine = MetalAmxEngine::new();
    let mut gpu = &engine;
    let make = |len, seed: usize| -> Vec<i32> {
        (0..len)
            .map(|i| {
                let v = ((i + 131 * seed) as u32)
                    .wrapping_mul(2654435761)
                    .rotate_left(7) as i32;
                if seed % 17 == 0 {
                    v
                } else {
                    v >> 15
                }
            })
            .collect()
    };
    for (delta, n) in [
        (true, 0),
        (true, 1),
        (true, 513),
        (false, 1),
        (false, 17),
        (false, 2051),
    ] {
        let (heads, d, qk, kv, vv) = if delta {
            (32, 128, 2048, 2048, 4096)
        } else {
            (16, 256, 4096, 512, 512)
        };
        let query = make(qk, 1);
        let keys: Vec<_> = (0..n).map(|i| make(kv, i + 2)).collect();
        let values: Vec<_> = (0..n).map(|i| make(vv, i + 100)).collect();
        let decays: Vec<_> = (0..n).map(|i| make(heads, i + 3)).collect();
        let ids: Vec<_> = (0..n).filter(|i| delta || n != 17 || i % 3 != 1).collect();
        let actual = gpu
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
        assert_eq!(actual.len(), 4096);
        for h in 0..heads {
            let q = h % 16;
            let k = if delta { q } else { h / 8 };
            let v = if delta { h } else { k };
            let mut coeff: Vec<_> = ids
                .iter()
                .map(|&j| {
                    let score = fixed::dot(&query[q * d..][..d], &keys[j][k * d..][..d]);
                    if delta {
                        fixed::mul(score, decays[j][h])
                    } else {
                        fixed::round_div(score.into(), 16)
                    }
                })
                .collect();
            if !delta {
                coeff = fixed::softmax(&coeff);
            }
            let mut col = Vec::with_capacity(ids.len());
            for i in 0..d {
                col.clear();
                col.extend(ids.iter().map(|&j| values[j][v * d + i]));
                assert_eq!(
                    actual[h * d + i],
                    fixed::dot(&coeff, &col),
                    "delta={delta} n={n} head={h} i={i}"
                );
            }
        }
    }
    assert!(gpu
        .causal(Causal {
            query: &[0; 2048],
            keys: &[vec![0; 2048]],
            values: &[vec![0; 4096]],
            mixing: Mixing::Delta(&[vec![0; 31]])
        })
        .is_err());
    assert!(gpu
        .causal(Causal {
            query: &[0; 4096],
            keys: &[],
            values: &[],
            mixing: Mixing::Attention(&[0])
        })
        .is_err());
}

#[cfg(feature = "spliff-apps")]
#[test]
fn delta_carry_cancels_across_tiles_before_rounding() {
    use spliff_apps::qwen4_full::{Causal, FullBackend, Mixing, SCALE};
    let engine = MetalAmxEngine::new();
    let mut gpu = &engine;
    let query = vec![SCALE; 2048];
    let mut keys = vec![vec![0; 2048]; 1025];
    let mut values = vec![vec![0; 4096]; 1025];
    let decays = vec![vec![SCALE; 32]; 1025];
    for row in 0..1024 {
        keys[row].fill(i32::MAX);
        values[row].fill(if row < 512 { i32::MAX } else { -i32::MAX });
    }
    // Two huge opposing partials cancel, then a half-step must round away from zero.
    for i in (0..2048).step_by(128) {
        keys[1024][i] = 1;
    }
    for (i, x) in values[1024].iter_mut().enumerate() {
        *x = if i % 2 == 0 { SCALE / 2 } else { -SCALE / 2 };
    }
    let out = gpu
        .causal(Causal {
            query: &query,
            keys: &keys,
            values: &values,
            mixing: Mixing::Delta(&decays),
        })
        .unwrap()
        .unwrap();
    assert!(out.chunks_exact(2).all(|x| x == [1, -1]));
}
