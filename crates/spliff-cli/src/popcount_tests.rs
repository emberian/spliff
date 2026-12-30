use spliff_apps::Builder;
use spliff_core::{BitSliceOp, PrivacyMode, TableSpec};
use spliff_cpu::CpuEngine;
use spliff_prover::{FusedTableEngine, TableInputStream};

struct Patterns;

fn pattern(row: u32) -> u32 {
    if row < 32 {
        (1u32 << row) - 1
    } else {
        row.wrapping_mul(0x9e3779b9) & 0x7fff_ffff
    }
}

impl TableInputStream for Patterns {
    fn total_rows(&self) -> u64 {
        8195
    }

    fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], hints: &mut [u32]) {
        for i in 0..n {
            let x = pattern(start as u32 + i as u32);
            for j in 0..31 {
                hints[j * n.div_ceil(32) + i / 32] |= ((x >> j) & 1) << (i % 32);
            }
        }
    }
}

fn compare(engine: &dyn FusedTableEngine) {
    let mut t = TableSpec {
        name: "popcount".into(),
        num_wires: 33,
        public_ties: 0,
        num_hints: 31,
        constraints: vec![],
        onehot_chunks: vec![],
        forward_schedule: (0..31)
            .map(|i| BitSliceOp::Hint {
                dst: i + 2,
                hint_idx: i,
            })
            .collect(),
    };
    let mut builder = Builder::new(&mut t);
    let a = builder.popcount(&(2..17).collect::<Vec<_>>());
    let b = builder.popcount(&(2..33).collect::<Vec<_>>());
    let c = builder.popcount(&a.clone().chain(b.clone()).collect::<Vec<_>>());
    let render = |e: &dyn FusedTableEngine, privacy| {
        let mut out = vec![];
        let mut start = 0u32;
        e.trace_table(
            &t,
            &Patterns,
            privacy,
            &mut |n, pack, words| {
                let width = t.num_wires as usize;
                let stride = (pack * width).div_ceil(256) * 8;
                let used = n.div_ceil(pack) * stride;
                for r in 0..n {
                    let x = pattern(start + r as u32);
                    let lo = (x & 0x7fff).count_ones();
                    let hi = x.count_ones();
                    let read = |range: std::ops::Range<u32>| {
                        range.enumerate().fold(0, |value, (i, wire)| {
                            let bit = (r % pack) * width + wire as usize;
                            let word = words[r / pack * stride + bit / 32];
                            value | (((word >> (bit % 32)) & 1) << i)
                        })
                    };
                    assert_eq!(read(a.clone()), lo);
                    assert_eq!(read(b.clone()), hi);
                    assert_eq!(read(c.clone()), lo.count_ones() + hi.count_ones());
                }
                start += n as u32;
                out.extend_from_slice(&words[..used]);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(u64::from(start), Patterns.total_rows());
        out
    };
    let expected = render(&CpuEngine::scalar(), PrivacyMode::default());
    assert!(!expected.is_empty());
    for mode in [PrivacyMode::default(), PrivacyMode::ZkConstantTime] {
        assert_eq!(expected, render(engine, mode), "{} {mode:?}", engine.name());
    }
}

#[test]
fn popcount_cpu() {
    compare(&CpuEngine::new());
}

#[test]
#[ignore = "requires CUDA Ampere"]
fn popcount_cuda() {
    compare(&spliff_cuda::CudaAmpereEngine::try_new().unwrap());
}

#[test]
#[ignore = "requires Vulkan 1.3 wave32"]
fn popcount_vulkan() {
    compare(&spliff_vulkan::VulkanRdnaEngine::try_new().unwrap());
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires Metal 4"]
fn popcount_metal() {
    compare(&spliff_metal::MetalAmxEngine::try_new().unwrap());
}
