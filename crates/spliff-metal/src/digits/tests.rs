use super::*;
use crate::MetalAmxEngine;
use spliff_core::{PrivacyMode, Transcript, P60};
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
