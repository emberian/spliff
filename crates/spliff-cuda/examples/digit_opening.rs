//! Exercise the resident digit path without a model or a multi-hour run.
//! cargo run --release -p spliff-cuda --example digit_opening -- 22020600
//! Synthetic coefficients and fixed challenges. This does not emit a receipt.
use spliff_core::{PrivacyMode, E4, P60};
use spliff_cuda::CudaAmpereEngine;
use spliff_prover::{stage1::DigitSource, FusedTableEngine};
use spliff_verify::{
    pcs::{
        layers::{Linear, Shape},
        PcsKey,
    },
    tensor_bin1::eq_e4,
};
use std::time::Instant;

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .expect("logical ring count")
        .parse()
        .unwrap();
    let shape = Shape::new(n, true).expect("invalid logical ring count");
    assert!(
        n >= 1 << 16 && shape.size / 8 <= 1 << 25,
        "unsupported padded size"
    );
    let source = DigitSource {
        rings: shape.size / 8,
        narrow: true,
        read: &|i| {
            if i % 7 == 0 {
                [0; 64]
            } else {
                std::array::from_fn(|k| ((i * 64 + k) as i16 >> 1) as i32)
            }
        },
    };
    let gpu = CudaAmpereEngine::try_new().unwrap();
    let f = |i: usize| E4([i as u64 + 1, 2, P60 - 3, 5]);
    let start = Instant::now();
    let h = gpu
        .resident_digits(source, 8192, PrivacyMode::ZkStructuralZeroSkip)
        .unwrap();
    let encoded = start.elapsed();
    let point: Vec<_> = (0..n.next_power_of_two().ilog2() as usize + 6)
        .map(f)
        .collect();
    let tau: Vec<_> = (0..source.rings.next_power_of_two().ilog2() as usize)
        .map(|i| f(31 + i))
        .collect();
    let linear = Linear::new(shape, &point, f(9), E4::ZERO);
    let key = PcsKey::universal();
    let (blocks, map) = h.indexed_blocks(key.freqs_for_width(8192).0).unwrap();
    assert_eq!(
        map.map_or(blocks.len(), |idx| idx.len()),
        shape.size.div_ceil(8192)
    );
    drop(blocks);
    let committed = start.elapsed();
    let range = h
        .range_from_points(&linear, &eq_e4(&point[..6]), &eq_e4(&tau[..6]), &tau)
        .unwrap();
    let mut rounds = 0;
    let end = range
        .tail(
            &std::array::from_fn(f),
            &std::array::from_fn(|i| [f(i), f(i + 1), f(i + 2)]),
            &mut |_| {
                rounds += 1;
                Some([f(rounds), f(4), f(5), f(6)])
            },
        )
        .unwrap();
    assert_eq!(rounds, 7 + tau.len());
    let ranged = start.elapsed();
    let p = h.partials(&(0..8192).map(f).collect::<Vec<_>>()).unwrap();
    let mut out = vec![[0i64; 64]; 8192];
    // Pick only the last block. Check addressing past the old limit and
    // distinguish encoded logical zero from literal tail padding.
    let mut coins = vec![[0i8; 64]; p.len()];
    coins.last_mut().unwrap()[0] = 1;
    h.fold(&coins, &mut out).unwrap();
    let elapsed = start.elapsed();
    let first = (coins.len() - 1) * 8192 / 8;
    for (i, row) in out.as_flattened().chunks_exact(512).enumerate() {
        if first + i >= source.rings {
            assert!(row.iter().all(|&v| v == 0));
            continue;
        }
        for (x, digits) in (source.read)(first + i)
            .into_iter()
            .zip(row.chunks_exact(8))
        {
            for (j, &v) in digits.iter().enumerate() {
                let code = ((x + 16384) >> (2 * j)) & 3;
                assert_eq!(v, i64::from(code - if j == 7 { 0 } else { 2 }));
            }
        }
    }
    println!("rings={n} encoded={encoded:?} blocks={:?} range={:?} partials_and_fold={:?} total={elapsed:?} endpoint={end:?}",committed-encoded,ranged-committed,elapsed-ranged);
}
