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
