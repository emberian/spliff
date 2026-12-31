use super::*;
use spliff_core::{
    field::{signed60, P60},
    E4,
};
use spliff_prover::{
    stage1::{DigitSource, DigitsHandle, Radix4Weights},
    ProveError,
};
use spliff_verify::pcs::{
    layers::{Linear, Shape},
    PcsKey,
};

const MODE: PrivacyMode = PrivacyMode::ZkStructuralZeroSkip;

fn elem(i: usize) -> E4 {
    E4(std::array::from_fn(|j| {
        ((4 * i + j + 1) as u64).wrapping_mul(0x9e3779b97f4a7c15) % P60
    }))
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn resident_digit_passes() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let key = PcsKey::universal();
    for (width, narrow) in [(1024, true), (2048, false), (4096, true), (8192, false)] {
        let rings = 3 * width / 8 + 5;
        let bias = if narrow { 16384 } else { 32768 };
        let read = |r: usize| {
            std::array::from_fn(|k| {
                if r < width / 4 {
                    0
                } else if k == 0 {
                    -bias
                } else if k == 1 {
                    bias - 1
                } else {
                    (elem(64 * r + k).0[0] % (2 * bias) as u64) as i32 - bias
                }
            })
        };
        let handle = engine
            .resident_digits(
                DigitSource {
                    rings,
                    narrow,
                    read: &read,
                },
                width,
                MODE,
            )
            .unwrap();
        let mut digits = vec![[0i8; 64]; rings * 8];
        handle.download(digits.as_flattened_mut()).unwrap();
        for (r, chunk) in digits.chunks_exact(8).enumerate() {
            for (x, ds) in read(r)
                .into_iter()
                .zip(chunk.as_flattened().chunks_exact(8))
            {
                for (j, &d) in ds.iter().enumerate() {
                    let raw = (((x + bias) >> (2 * j)) & 3) as i8;
                    assert_eq!(d, if narrow && j == 7 { raw } else { raw - 2 });
                }
            }
        }
        if width <= 2048 {
            for factored in [false, true] {
                check_range(
                    &*handle,
                    digits.as_flattened(),
                    rings,
                    narrow,
                    width,
                    factored,
                );
            }
        }
        let spectra = handle.blocks(key.freqs_for_width(width).0).unwrap();
        let (unique, ids) = handle.indexed_blocks(key.freqs_for_width(width).0).unwrap();
        assert_eq!(ids.unwrap(), &[0, 0, 1, 2]);
        assert_eq!(unique.len(), 3);
        assert_eq!(unique[2], spectra[3]);
        if width == 2048 {
            let mut upper: Vec<_> = (0..width).map(read).collect();
            let actual = handle.upper_blocks(key.prepared_freqs(), &upper).unwrap();
            let slots: Vec<_> = upper
                .iter()
                .map(|row| {
                    let mut v = row.map(|x| signed60(x.into()));
                    spliff_core::field::transform_ring60(&mut v, false);
                    v
                })
                .collect();
            assert_eq!(
                actual[0].map(PcsKey::finish_frequency_dot),
                key.commit_block_coeff_dense(&slots)
            );
            upper[0][0] = 32768;
            assert!(matches!(
                handle.upper_blocks(key.prepared_freqs(), &upper),
                Err(ProveError::Unsupported)
            ));
        }
        let weights: Vec<_> = (0..width).map(elem).collect();
        let partials = handle.partials(&weights).unwrap();
        let coins: Vec<[i8; 64]> = (0..4)
            .map(|b| std::array::from_fn(|i| ((i + b * 3) % 5) as i8 - 2))
            .collect();
        let mut folded = vec![[0i64; 64]; width];
        handle.fold(&coins, &mut folded).unwrap();
        let mut expected = vec![[0i64; 64]; width];
        assert_eq!((spectra.len(), partials.len()), (4, 4));
        for (b, block) in digits.chunks(width).enumerate() {
            assert_eq!(
                spectra[b].map(PcsKey::finish_frequency_dot),
                key.commit_block_radix4(block, false)
            );
            let mut sums = [E4::ZERO; 64];
            for (i, row) in block.iter().enumerate() {
                for (k, &d) in row.iter().enumerate() {
                    sums[k] = sums[k].add(weights[i].scale(signed60(i128::from(d))));
                    for (l, &c) in coins[b].iter().enumerate() {
                        let product = i64::from(c) * i64::from(d);
                        expected[i][(k + l) % 64] += if k + l < 64 { product } else { -product };
                    }
                }
            }
            assert_eq!(partials[b], sums);
        }
        assert!(folded == expected);
        assert!(matches!(
            handle.fold(&[[3; 64]; 4], &mut folded),
            Err(ProveError::Layout)
        ));
    }
}

fn mix(x: E4, y: E4, t: E4) -> E4 {
    x.add(y.sub(x).mul(t))
}

fn evaluate([l, eq, w]: [E4; 3], alpha: E4, beta: E4) -> E4 {
    let q = w.mul(w.add(E4::ONE));
    let p4 = q.mul(q.sub(E4::from_scalar(2)));
    let p2 = w.mul(w.sub(E4::ONE));
    l.mul(w).add(eq.mul(alpha.mul(p4).add(beta.mul(p2))))
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn factored_range_crosses_power_of_two() {
    // Pad rings extend tau by a variable without changing the linear point.
    let gpu = VulkanRdnaEngine::try_new().unwrap();
    let source = DigitSource {
        rings: 1024 + 2,
        narrow: true,
        read: &|i| {
            if i % 7 == 0 {
                [0; 64]
            } else {
                std::array::from_fn(|k| ((i * 64 + k) as i16 >> 1) as i32)
            }
        },
    };
    let handle = gpu.resident_digits(source, 2048, MODE).unwrap();
    let mut digits = vec![0; source.rings * 512];
    handle.download(&mut digits).unwrap();
    check_range(&*handle, &digits, source.rings, true, 2048, true);
}

// Compare every grid and the final bound value with a dense scalar
// evaluation. Include biased zeros, unstructured pads and absent rings.
pub(crate) fn check_range(
    handle: &dyn DigitsHandle,
    bytes: &[i8],
    rings: usize,
    narrow: bool,
    width: usize,
    factored: bool,
) {
    use spliff_verify::tensor_bin1::eq_e4;
    let data = rings - 2;
    let n = rings.next_power_of_two();
    let bits = n.ilog2() as usize;
    let point: Vec<_> = (0..6 + data.next_power_of_two().ilog2() as usize)
        .map(elem)
        .collect();
    let tau: Vec<_> = (0..bits).map(|i| elem(i + 100)).collect();
    let linear = Linear {
        shape: Shape {
            data,
            size: rings * 8,
            narrow,
        },
        point: &point,
        scale: elem(123),
        pads: vec![[elem(73); 64], std::array::from_fn(elem)],
        target: E4::ZERO,
    };
    let (high, tau_hi) = if factored {
        (eq_e4(&point[6..]), eq_e4(&tau))
    } else {
        (
            (0..data).map(elem).collect(),
            (0..n).map(|i| elem(i + 100)).collect(),
        )
    };
    let low: [E4; 64] = std::array::from_fn(elem);
    let tau_lo: [E4; 64] = std::array::from_fn(|i| elem(i + 61));
    let range = if factored {
        handle.range_from_points(&linear, &low, &tau_lo, &tau)
    } else {
        handle.range(Radix4Weights {
            linear: &linear,
            high: &high,
            low: &low,
            tau_lo: &tau_lo,
            tau_hi: &tau_hi,
        })
    }
    .unwrap();
    let mut quads = vec![[E4::ZERO; 2]; 512];
    let table = std::array::from_fn(|j| elem(j + 2048));
    let factors = std::array::from_fn(|t| std::array::from_fn(|i| elem(71 + 3 * t + i)));
    let mut grid = [E4::ZERO; 6];
    let mut rows = Vec::new();
    let challenge = |round: usize| std::array::from_fn::<_, 4, _>(|i| elem(500 + round * 4 + i));
    let [x, scale, alpha, beta] = challenge(0);
    for r in 0..n {
        for k in 0..64 {
            let l = if r < data {
                high[r].mul(linear.scale).mul(low[k])
            } else if r < rings {
                linear.pads[r - data][k]
            } else {
                E4::ZERO
            };
            let eq = tau_hi[r].mul(tau_lo[k]);
            let off = (r * 64 + k) * 8;
            let pair: [E4; 2] = std::array::from_fn(|j| {
                let start = off + 4 * j;
                let code = bytes
                    .get(start..start + 4)
                    .unwrap_or(&[0; 4])
                    .iter()
                    .rev()
                    .fold(0usize, |v, &d| 4 * v + (d + 2) as usize);
                let bin = &mut quads[j * 256 + code];
                bin[0] = bin[0].add(l);
                bin[1] = bin[1].add(eq);
                table[code]
            });
            for (t, sum) in grid.iter_mut().enumerate() {
                let [s, a, b] = factors[t];
                *sum = sum.add(evaluate(
                    [
                        l.mul(s),
                        eq,
                        mix(pair[0], pair[1], E4::from_scalar(t as u64)),
                    ],
                    a,
                    b,
                ));
            }
            rows.push([l.mul(scale), eq, mix(pair[0], pair[1], x)]);
        }
    }
    assert_eq!(range.quads(), quads);
    // Another lease may use the arena across the transcript boundary.
    handle.partials(&vec![elem(9); width]).unwrap();
    let mut round = 0;
    let result = range
        .tail(&table, &factors, &mut |got| {
            let reply = challenge(round);
            if round == 0 {
                assert_eq!(got, grid);
            } else {
                let mut want = [E4::ZERO; 6];
                for i in 0..rows.len() / 2 {
                    let [a, b] = [rows[2 * i], rows[2 * i + 1]];
                    let at = |x| std::array::from_fn(|j| mix(a[j], b[j], x));
                    for (t, sum) in want.iter_mut().enumerate() {
                        *sum = sum.add(evaluate(at(E4::from_scalar(t as u64)), alpha, beta));
                    }
                    rows[i] = at(reply[0]);
                }
                rows.truncate(rows.len() / 2);
                assert_eq!(got, want, "round {round}");
            }
            round += 1;
            Some(reply)
        })
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(result, rows[0][2]);
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn digit_errors() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let source = DigitSource {
        rings: 1,
        narrow: true,
        read: &|_| [16384; 64],
    };
    assert!(matches!(
        engine.resident_digits(source, 1024, PrivacyMode::ZkConstantTime),
        Err(ProveError::Unsupported)
    ));
    assert!(matches!(
        engine.resident_digits(source, 1024, MODE),
        Err(ProveError::InvalidRow)
    ));
    let source = DigitSource {
        rings: 129 * 128,
        narrow: false,
        read: &|_| [-32768; 64],
    };
    let handle = engine.resident_digits(source, 1024, MODE).unwrap();
    assert!(matches!(
        handle.fold(&[[2; 64]; 129], &mut vec![[0; 64]; 1024]),
        Err(ProveError::Response)
    ));
}

#[test]
#[ignore = "requires Vulkan hardware"]
fn representative_indices_cross_shards() {
    let engine = VulkanRdnaEngine::try_new().unwrap();
    let source = DigitSource {
        rings: 1027,
        narrow: true,
        read: &|i| if i < 1024 { [0; 64] } else { [17; 64] },
    };
    // Each shard has its own representative. The last block is ragged.
    let handle = crate::digits::upload_sharded(&engine, source, 1024, 512).unwrap();
    let key = PcsKey::universal();
    let (unique, ids) = handle.indexed_blocks(key.prepared_freqs()).unwrap();
    assert_eq!(ids.unwrap(), [0, 0, 0, 0, 1, 1, 1, 1, 2]);
    assert_eq!(unique.len(), 3);
    assert_eq!(unique[0], unique[1]);
    assert_ne!(unique[0], unique[2]);
}
