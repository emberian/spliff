//! Deterministic input and measurement protocol for fused table engines.
use spliff_core::{srel::SparseRow, BitSliceOp::*, PrivacyMode, TableSpec};
use spliff_prover::{FusedTableEngine, TableInputStream};
use std::time::Instant;
mod fixture;

struct Counter(u64);
impl TableInputStream for Counter {
    fn total_rows(&self) -> u64 {
        self.0
    }
    fn fill_batch(&self, start: u64, count: usize, _: &mut [u32], h: &mut [u32]) {
        if count == 0 {
            return;
        }
        // [plane number, absolute block index] addresses are independent
        // of the host backend's vector length or request order.
        for (plane, dst) in h.chunks_exact_mut(count.div_ceil(32)).enumerate() {
            let mut base = start / 128;
            let mut cursor = 0;
            while cursor < count {
                let block = fixture::block((plane as u128) << 64 | base as u128);
                let offset = ((start + cursor as u64) % 128) as usize;
                let len = (128 - offset).min(count - cursor);
                if len == 128 && cursor % 32 == 0 {
                    for j in 0..4 {
                        dst[cursor / 32 + j] = (block >> (32 * j)) as u32;
                    }
                    cursor += 128;
                    base += 1;
                    continue;
                }
                let mut bits = block >> offset;
                let mut remaining = len;
                while remaining != 0 {
                    let shift = cursor % 32;
                    let take = (32 - shift).min(remaining);
                    let part = (bits as u32) & (u32::MAX >> (32 - take));
                    if shift == 0 {
                        dst[cursor / 32] = part;
                    } else {
                        dst[cursor / 32] |= part << shift;
                    }
                    bits >>= take;
                    remaining -= take;
                    cursor += take;
                }
                base += 1;
            }
        }
    }
}

fn table() -> TableSpec {
    let mut ops: Vec<_> = (0..62)
        .map(|hint_idx| Hint {
            dst: 2 + hint_idx,
            hint_idx,
        })
        .collect();
    let mut constraints = Vec::new();
    for dst in 64..1024 {
        let (a, b, c) = (dst - 61, dst - 15, dst - 2);
        ops.push(match dst % 4 {
            0 | 1 => {
                constraints.push(SparseRow::product(vec![(dst, 1)], a, b));
                And { dst, a, b }
            }
            2 => Xor { dst, a, b },
            _ => Maj3 { dst, a, b, c },
        });
    }
    TableSpec {
        name: "mixed".into(),
        num_wires: 1024,
        num_hints: 62,
        public_ties: 0,
        constraints,
        forward_schedule: ops,
        onehot_chunks: vec![],
    }
}

pub fn run(engine: &dyn FusedTableEngine) {
    let args: Vec<_> = std::env::args().collect();
    let rows = args.get(1).map_or(8192, |s| s.parse().unwrap());
    let trials = args.get(2).map_or(9, |s| s.parse::<usize>().unwrap());
    assert!(trials % 2 == 1 && rows > 0);

    let spec = table();
    let input = Counter(rows);
    let run = || engine.prove_table_fused(0, &spec, &input, &[79; 32], PrivacyMode::default());
    let expected = run();
    let t = expected.telemetry;
    assert!(t.estimated_dram_bytes_moved <= 2 * t.total_witness_bits.div_ceil(8));
    t.assert_no_reread_regression();
    println!("device={} rows={rows} wires={} threads={} panels={} witness_bytes={} estimated_bytes={} digest={:02x?}",
        engine.name(),spec.num_wires,std::env::var("RAYON_NUM_THREADS").unwrap_or_else(|_|"auto".into()),expected.num_panels,
        t.total_witness_bits.div_ceil(8),t.estimated_dram_bytes_moved,expected.panel_commitments_digest);
    let mut elapsed = Vec::new();
    for _ in 0..trials {
        let start = Instant::now();
        let got = std::hint::black_box(run());
        elapsed.push(start.elapsed().as_nanos());
        assert_eq!(
            got.panel_commitments_digest,
            expected.panel_commitments_digest
        );
        assert_eq!(got.folded_z, expected.folded_z);
        assert_eq!(got.folded_b4_cm, expected.folded_b4_cm);
    }
    println!("samples_ns={elapsed:?}");
    elapsed.sort_unstable();
    println!("median_ns={}", elapsed[trials / 2]);
}
