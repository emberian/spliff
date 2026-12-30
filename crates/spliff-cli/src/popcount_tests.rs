use spliff_apps::Builder;
use spliff_core::{BitSliceOp, PrivacyMode, TableSpec};
use spliff_cpu::CpuEngine;
use spliff_prover::{FusedTableEngine, TableInputStream};

struct Patterns;

impl TableInputStream for Patterns {
    fn total_rows(&self) -> u64 {
        8195
    }

    fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], hints: &mut [u32]) {
        for i in 0..n {
            let row = start as u32 + i as u32;
            let x = if row < 32 {
                (1u32 << row) - 1
            } else {
                row.wrapping_mul(0x9e3779b9)
            };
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
    builder.popcount(&a.chain(b).collect::<Vec<_>>());
    let render = |e: &dyn FusedTableEngine| {
        let mut out = vec![];
        e.trace_table(
            &t,
            &Patterns,
            PrivacyMode::ZkConstantTime,
            &mut |n, pack, words| {
                let used = n.div_ceil(pack) * (pack * t.num_wires as usize).div_ceil(256) * 8;
                out.extend_from_slice(&words[..used]);
                Ok(())
            },
        )
        .unwrap();
        out
    };
    let expected = render(&CpuEngine::scalar());
    assert!(!expected.is_empty());
    assert_eq!(expected, render(engine), "{}", engine.name());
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
