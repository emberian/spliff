//! Unified-memory Metal 4 replay and recursive PCS backend.
#[cfg(all(test, target_os = "macos"))]
mod compact;
#[cfg(target_os = "macos")]
mod digits;
#[cfg(target_os = "macos")]
mod gpu;
#[cfg(target_os = "macos")]
mod plan;
#[cfg(target_os = "macos")]
mod pm60;
#[cfg(target_os = "macos")]
mod qwen4;
#[cfg(target_os = "macos")]
mod standalone;
pub use spliff_core::b4::CompactHash;
#[cfg(target_os = "macos")]
mod runtime;
use spliff_core::{PrivacyMode, TableSpec};
use spliff_prover::{FoldedTableState, FusedTableEngine, TableInputStream};

pub struct MetalAmxEngine {
    #[cfg(target_os = "macos")]
    device: runtime::Device,
    #[cfg(target_os = "macos")]
    matrices: std::sync::Mutex<qwen4::Cache>,
    #[cfg(not(target_os = "macos"))]
    fallback: spliff_cpu::CpuEngine,
}

impl MetalAmxEngine {
    pub fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            Self::try_new().expect("Metal 4 initialization")
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {
                fallback: spliff_cpu::CpuEngine::new(),
            }
        }
    }
    /// Explicit device availability for callers that want to select another
    /// engine on systems without Metal 4.
    pub fn try_new() -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        {
            Ok(Self {
                device: runtime::Device::new(&format!(
                    concat!(
                        "#define B4_RANK {}u\n#define B4_P1 {}u\n#define B4_P2 {}u\n",
                        "#define REPLAY_ROWS {}u\n#define BIN1_R {}u\n#define FOLD_TAU {}u\n{}"
                    ),
                    spliff_core::B4_RANK,
                    spliff_core::b4::PRIMES[0],
                    spliff_core::b4::PRIMES[1],
                    spliff_cpu::panel::PROJECTIONS,
                    spliff_prover::stage1::BIN1_R,
                    standalone::FOLD_TAU,
                    concat!(
                        include_str!("kernels.metal"),
                        include_str!("compact.metal"),
                        include_str!("../../spliff-cuda/kernels/compact.cuh"),
                        include_str!("sha.metal"),
                        include_str!("keccak.metal"),
                        include_str!("pm60.metal"),
                        include_str!("digits.metal"),
                        include_str!("range.metal"),
                        include_str!("stage2.metal"),
                        include_str!("qwen4.metal"),
                    )
                ))?,
                matrices: Default::default(),
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            Err("Metal 4 requires macOS".into())
        }
    }
}
impl Default for MetalAmxEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl FusedTableEngine for MetalAmxEngine {
    #[cfg(target_os = "macos")]
    fn project_i16(
        &self,
        weights: &[i16],
        r: &[spliff_core::E4],
    ) -> Result<Vec<spliff_core::E4>, spliff_prover::ProveError> {
        qwen4::project(&self.device, weights, r)
    }

    #[cfg(target_os = "macos")]
    fn project_cached_i16(
        &self,
        name: &str,
        first: usize,
        cols: usize,
        r: &[spliff_core::E4],
    ) -> Result<Vec<spliff_core::E4>, spliff_prover::ProveError> {
        qwen4::project_cached(self, name, first, cols, r)
    }

    #[cfg(target_os = "macos")]
    fn dominance_raw(
        &self,
        raw: &[i64],
        shifts: &[u8],
        winner: usize,
        winner_q20: i32,
    ) -> Result<Vec<i64>, spliff_prover::ProveError> {
        qwen4::dominance(&self.device, raw, shifts, winner, winner_q20)
    }

    #[cfg(target_os = "macos")]
    fn resident_digits(
        &self,
        source: spliff_prover::stage1::DigitSource<'_>,
        width: usize,
        privacy: PrivacyMode,
    ) -> Result<Box<dyn spliff_prover::stage1::DigitsHandle + '_>, spliff_prover::ProveError> {
        digits::prepare(self.device.job(privacy), source, width)
    }

    #[cfg(target_os = "macos")]
    fn radix4_blocks(
        &self,
        key: &[[u64; 128]],
        digits: &[i8],
        privacy: PrivacyMode,
    ) -> Result<Vec<spliff_prover::stage1::BlockSpectrum>, spliff_prover::ProveError> {
        pm60::radix4(&self.device.job(privacy), key, digits)
    }

    #[cfg(target_os = "macos")]
    fn radix4_tail(
        &self,
        input: &spliff_prover::stage1::Radix4Tail<'_>,
        bind: &mut spliff_prover::stage1::Radix4Bind<'_>,
    ) -> Result<spliff_core::E4, spliff_prover::ProveError> {
        digits::radix4_tail(
            &self.device.job(PrivacyMode::ZkStructuralZeroSkip),
            input,
            bind,
        )
    }

    fn accelerated_b4(&self) -> bool {
        cfg!(target_os = "macos")
    }

    #[cfg(target_os = "macos")]
    fn packed_b4(
        &self,
        fl: &spliff_prover::stage1::FoldedLayout,
        words: &[u64],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        standalone::packed(&self.device.job(privacy), fl, words)
    }

    #[cfg(target_os = "macos")]
    fn resident_b4_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a spliff_prover::stage1::FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> Result<Box<dyn spliff_prover::stage1::ResidentFold + 'a>, spliff_prover::ProveError> {
        standalone::trace(self.device.job(privacy), s, fl, streams, statement, true)
    }

    #[cfg(target_os = "macos")]
    fn resident_fold<'a>(
        &'a self,
        s: &'a spliff_core::SrelBundle,
        fl: &'a spliff_prover::stage1::FoldedLayout,
        streams: &[&dyn TableInputStream],
        statement: &[u8],
        privacy: PrivacyMode,
    ) -> Result<Box<dyn spliff_prover::stage1::ResidentFold + 'a>, spliff_prover::ProveError> {
        standalone::trace(self.device.job(privacy), s, fl, streams, statement, false)
    }

    fn name(&self) -> &'static str {
        #[cfg(target_os = "macos")]
        {
            "spliff-metal4"
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.fallback.name()
        }
    }
    fn trace_table(
        &self,
        spec: &TableSpec,
        input: &dyn TableInputStream,
        privacy: PrivacyMode,
        sink: &mut spliff_prover::stage1::TraceSink<'_>,
    ) -> Result<(), spliff_prover::ProveError> {
        #[cfg(target_os = "macos")]
        return self.render_rows(spec, input, privacy, sink);
        #[cfg(not(target_os = "macos"))]
        self.fallback.trace_table(spec, input, privacy, sink)
    }
    fn commit_binary_packed(
        &self,
        columns: &[Vec<u64>],
        width: usize,
        chunks: &[spliff_core::OneHotChunkSpec],
        privacy: PrivacyMode,
    ) -> Result<Vec<u32>, spliff_prover::ProveError> {
        #[cfg(target_os = "macos")]
        return self.commit_binary_tiles(columns, width, chunks, privacy);
        #[cfg(not(target_os = "macos"))]
        self.fallback
            .commit_binary_packed(columns, width, chunks, privacy)
    }
    fn prove_table_fused(
        &self,
        table_idx: u16,
        spec: &TableSpec,
        inputs: &dyn TableInputStream,
        fold_seed: &[u8; 32],
        privacy: PrivacyMode,
    ) -> FoldedTableState {
        #[cfg(target_os = "macos")]
        {
            self.run(table_idx, spec, inputs, fold_seed, privacy)
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.fallback
                .prove_table_fused(table_idx, spec, inputs, fold_seed, privacy)
        }
    }
}
#[cfg(all(test, target_os = "macos"))]
#[test]
fn compile_pipelines() {
    let engine = MetalAmxEngine::try_new().unwrap();
    let _pool = runtime::Pool::new();
    let key = spliff_core::b4::key(3);
    let prepared = spliff_cpu::b4::Plan::new(&key);
    let words = prepared.key.len() * 2;
    let job = engine.device.job(PrivacyMode::default());
    let mut replay = job.buffer(words);
    let mut tiled = job.buffer(words);
    plan::prepared_key(&mut replay, &prepared.key);
    let (first, rest) = key.split_at(spliff_core::B4_RANK);
    plan::native_key(&mut tiled, 0, first);
    plan::native_key(&mut tiled, 1, rest);
    // SAFETY: both buffers were initialized on the host and never submitted.
    assert!(unsafe { replay.read(words) == tiled.read(words) });
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn partial_public_words_and_popcount_at_window_boundary() {
    use spliff_core::BitSliceOp::*;
    struct Rows;
    impl TableInputStream for Rows {
        fn total_rows(&self) -> u64 {
            35
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            for i in 0..n {
                let x = (start as u32 + i as u32 + 1).wrapping_mul(0x9e3779b9);
                p[2 * i] |= x;
                p[2 * i + 1] |= x.rotate_left(7) | !31;
                h[i / 32] |= (x & 1) << (i % 32);
            }
        }
    }
    let mut ops = vec![Hint {
        dst: 39,
        hint_idx: 0,
    }];
    ops.extend((40..8160).map(|dst| Xor {
        dst,
        a: 39,
        b: 2 + dst % 37,
    }));
    ops.push(PopCount {
        dst: 8160,
        inputs: (8129..8160).collect(),
    });
    // Exercise both sides of the four/five-bit boundary. Each tree
    // captures its inputs before overwriting any aliased destination.
    for (dst, arity) in [(8100, 15), (8110, 16), (8120, 1)] {
        ops.push(PopCount {
            dst,
            inputs: (0..arity).map(|i| dst + i % 5).collect(),
        });
    }
    let spec = TableSpec {
        name: "window".into(),
        num_wires: 8165,
        public_ties: 37,
        num_hints: 1,
        constraints: vec![],
        onehot_chunks: vec![],
        forward_schedule: ops,
    };
    let trace = |engine: &dyn FusedTableEngine| {
        let mut words = Vec::new();
        engine
            .trace_table(&spec, &Rows, PrivacyMode::ZkConstantTime, &mut |_, _, w| {
                words.extend_from_slice(w);
                Ok(())
            })
            .unwrap();
        words
    };
    assert_eq!(
        trace(&MetalAmxEngine::new()),
        trace(&spliff_cpu::CpuEngine::scalar())
    );
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn shared_panels_match_scalar_and_neon() {
    use spliff_core::{srel::SparseRow, BitSliceOp::*};
    use spliff_cpu::composite::PanelWorker;
    use spliff_cpu::CpuEngine;
    struct Stream(u64);
    impl TableInputStream for Stream {
        fn total_rows(&self) -> u64 {
            self.0
        }
        fn fill_batch(&self, start: u64, n: usize, p: &mut [u32], h: &mut [u32]) {
            let pitch = n.div_ceil(32);
            for i in 0..n {
                let x = (start as u32 + i as u32).wrapping_mul(0x9e3779b9);
                p[i] = x >> 11;
                for bit in 0..3 {
                    h[bit * pitch + i / 32] |= ((x >> bit) & 1) << (i % 32);
                }
            }
        }
    }
    let gpu = MetalAmxEngine::try_new().unwrap();
    assert_eq!(gpu.label(), gpu.name());
    assert!(std::ptr::addr_eq(gpu.shared_engine().unwrap(), &gpu));
    let mut fleet = spliff_cpu::composite::CompositeEngine::new(0);
    fleet.add(
        MetalAmxEngine::try_new().unwrap(),
        std::time::Duration::from_millis(4),
    );
    for (width, rows, mode) in [
        (12, 0, PrivacyMode::ZkConstantTime),
        (12, 8195, PrivacyMode::ZkStructuralZeroSkip),
        // Two full grids followed by a reused slot with a short last column.
        (12, 2 * 1024 * 64 + 67, PrivacyMode::ZkStructuralZeroSkip),
        (71, 517, PrivacyMode::ZkConstantTime),
    ] {
        let t = TableSpec {
            name: "metal".into(),
            num_wires: width,
            public_ties: 1,
            num_hints: 3,
            onehot_chunks: vec![],
            constraints: vec![
                SparseRow::product(vec![(6, 1)], 3, 4),
                SparseRow::linear(vec![]),
            ],
            forward_schedule: vec![
                Hint {
                    dst: 3,
                    hint_idx: 0,
                },
                Hint {
                    dst: 4,
                    hint_idx: 1,
                },
                Hint {
                    dst: 5,
                    hint_idx: 2,
                },
                And { dst: 6, a: 3, b: 4 },
                Not { dst: 7, a: 2 },
                Maj3 {
                    dst: 8,
                    a: 3,
                    b: 4,
                    c: 5,
                },
                Xor { dst: 9, a: 5, b: 2 },
                SkipAdd {
                    dst_lo: 10,
                    dst_hi: 11,
                    inputs: [2, 3, 4, 5, 6, 7, 8],
                },
            ],
        };
        let run =
            |e: &dyn FusedTableEngine| e.prove_table_fused(3, &t, &Stream(rows), &[83; 32], mode);
        let expected = run(&CpuEngine::scalar());
        let trace = |e: &dyn FusedTableEngine| {
            let mut batches = Vec::new();
            e.trace_table(&t, &Stream(rows), mode, &mut |n, pack, w| {
                batches.push((n, pack, w.to_vec()));
                Ok(())
            })
            .unwrap();
            batches
        };
        assert!(trace(&gpu) == trace(&CpuEngine::scalar()));
        for got in [run(&CpuEngine::new()), run(&gpu), run(&fleet)] {
            got.telemetry.assert_no_reread_regression();
            assert_eq!(expected.folded_z, got.folded_z);
            assert_eq!(expected.folded_b4_cm, got.folded_b4_cm);
            assert_eq!(
                expected.panel_commitments_digest,
                got.panel_commitments_digest
            );
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn sparse_chunks_and_window_boundaries() {
    use spliff_core::{BitSliceOp::*, OneHotChunkSpec};
    use spliff_cpu::CpuEngine;
    struct Rows;
    impl TableInputStream for Rows {
        fn total_rows(&self) -> u64 {
            35
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
            for i in 0..n {
                for (base, mask) in [(0, 3), (4, 255), (260, 15), (276, 8191)] {
                    let pos = base + (((i + start as usize) * 977 + 8191) & mask);
                    h[pos * n.div_ceil(32) + i / 32] |= 1 << (i & 31);
                }
            }
        }
    }
    let mut t = TableSpec {
        name: "sha256".into(),
        num_wires: 20272,
        num_hints: 276 + 8192,
        public_ties: 0,
        onehot_chunks: vec![
            OneHotChunkSpec {
                base_wire: 254,
                log_width: 2,
            },
            OneHotChunkSpec {
                base_wire: 512,
                log_width: 8,
            },
            OneHotChunkSpec {
                base_wire: 799,
                log_width: 4,
            },
            OneHotChunkSpec {
                base_wire: 821,
                log_width: 13,
            },
        ],
        constraints: vec![],
        forward_schedule: vec![],
    };
    for (hint_idx, dst) in (254..258)
        .chain(512..768)
        .chain(799..815)
        .chain(821..9013)
        .enumerate()
    {
        t.forward_schedule.push(Hint {
            dst,
            hint_idx: hint_idx as u32,
        });
    }
    for dst in 9013..19500 {
        t.forward_schedule.push(Xor {
            dst,
            a: dst - 1,
            b: 1,
        });
    }
    t.forward_schedule.extend([
        // SkipAdd aliases its inputs. Define the two initial zero planes
        // explicitly so the schedule also passes read-before-write checks.
        Xor {
            dst: 819,
            a: 1,
            b: 1,
        },
        Xor {
            dst: 820,
            a: 1,
            b: 1,
        },
        SkipAdd {
            dst_lo: 819,
            dst_hi: 820,
            inputs: [820, 1, 819, 254, 799, 807, 19499],
        },
        Not {
            dst: 19499,
            a: 19499,
        },
        And {
            dst: 20001,
            a: 19499,
            b: 820,
        },
    ]);
    let gpu = MetalAmxEngine::new();
    // Exercise both word packing paths with padding in the final column.
    for width in [20272, 20480] {
        t.num_wires = width;
        let run =
            |e: &dyn FusedTableEngine, mode| e.prove_table_fused(1, &t, &Rows, &[27; 32], mode);
        let want = run(&CpuEngine::scalar(), PrivacyMode::ZkConstantTime);
        for mode in [
            PrivacyMode::ZkConstantTime,
            PrivacyMode::ZkStructuralZeroSkip,
        ] {
            let got = run(&gpu, mode);
            assert!(got.folded_z == want.folded_z);
            assert!(got.folded_b4_cm == want.folded_b4_cm);
            assert_eq!(got.panel_commitments_digest, want.panel_commitments_digest);
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn global_columns_match_reference() {
    use spliff_core::{srel::SparseRow, BitSliceOp, OneHotChunkSpec, SrelBundle};
    struct Pointer;
    impl TableInputStream for Pointer {
        fn total_rows(&self) -> u64 {
            131
        }
        fn fill_batch(&self, start: u64, n: usize, _: &mut [u32], h: &mut [u32]) {
            for i in 0..n {
                h[((start as usize + i) * 13 % 256) * n.div_ceil(32) + i / 32] |= 1 << (i % 32);
            }
        }
    }
    let spec = TableSpec {
        name: "affine pointer".into(),
        num_wires: 259,
        num_hints: 256,
        public_ties: 0,
        constraints: vec![SparseRow::affine_bit(vec![(1, 1), (3, -1)])],
        onehot_chunks: vec![OneHotChunkSpec {
            base_wire: 3,
            log_width: 8,
        }],
        forward_schedule: (0..256)
            .map(|i| BitSliceOp::Hint {
                dst: 3 + i,
                hint_idx: i,
            })
            .collect(),
    };
    let s = SrelBundle {
        name: "global".into(),
        tables: vec![spec],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let metal = MetalAmxEngine::new();
    let mode = PrivacyMode::ZkConstantTime;
    let proof =
        spliff_prover::links::prove_with_engine(&metal, &s, &[], &[&Pointer], mode).unwrap();
    assert!(proof == spliff_prover::links::prove(&s, &[], &[&Pointer]).unwrap());
    let cpu = spliff_cpu::CpuEngine::new();
    // An odd number of selectors exercises the final half-word. With
    // no dense rings the gather must initialize the complete image.
    let full = [OneHotChunkSpec {
        base_wire: 0,
        log_width: 8,
    }];
    let mut only = vec![vec![0u64; 4]; 33];
    only[0][0] = 1;
    only[32][3] = 1 << 63;
    let skip = PrivacyMode::ZkStructuralZeroSkip;
    assert_eq!(
        metal.commit_binary_packed(&only, 256, &full, skip).unwrap(),
        cpu.commit_binary_packed(&only, 256, &full, mode).unwrap()
    );
    only.fill(vec![0; 4]);
    assert!(metal
        .commit_binary_packed(&only, 256, &[], skip)
        .unwrap()
        .iter()
        .all(|&x| x == 0));
    // A misaligned 8192-bit chunk spans two device descriptors.
    let chunks = [OneHotChunkSpec {
        base_wire: 2,
        log_width: 13,
    }];
    let mut columns = vec![vec![0u64; 129]; 3];
    columns[0][0] = 4;
    columns[1][128] = 2;
    let expected = cpu
        .commit_binary_packed(&columns, 8194, &chunks, mode)
        .unwrap();
    for privacy in [mode, PrivacyMode::ZkStructuralZeroSkip] {
        let got = metal
            .commit_binary_packed(&columns, 8194, &chunks, privacy)
            .unwrap();
        assert!(got == expected);
    }
    columns[0][128] = 2;
    assert!(matches!(
        metal.commit_binary_packed(&columns, 8194, &chunks, mode),
        Err(spliff_prover::ProveError::InvalidRow)
    ));
    let run =
        |e: &dyn FusedTableEngine| e.prove_table_fused(0, &s.tables[0], &Pointer, &[9; 32], mode);
    assert_eq!(
        run(&metal).panel_commitments_digest,
        run(&cpu).panel_commitments_digest
    );
}
