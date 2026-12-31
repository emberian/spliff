//! A selector spanning eight B4 rings. Each index occurs 32 times at 65,536 rows.
use spliff_core::{BitSliceOp, OneHotChunkSpec, SrelBundle, TableSpec};
use spliff_prover::TableInputStream;

const LOG: u8 = 11;
const WIDTH: u32 = 1 << LOG;

pub struct OneHot(pub u64);

impl TableInputStream for OneHot {
    fn total_rows(&self) -> u64 {
        self.0
    }

    fn fill_batch(&self, start: u64, n: usize, public: &mut [u32], hints: &mut [u32]) {
        assert!(public.is_empty());
        hints.fill(0);
        for row in 0..n {
            let idx = ((start as usize + row) * 977 + 31) % WIDTH as usize;
            hints[idx * n.div_ceil(32) + row / 32] |= 1 << (row % 32);
        }
    }
}

pub fn onehot() -> SrelBundle {
    SrelBundle {
        name: "onehot".into(),
        tables: vec![TableSpec {
            name: "onehot".into(),
            num_wires: WIDTH + 2,
            num_hints: WIDTH,
            public_ties: 0,
            constraints: vec![],
            onehot_chunks: vec![OneHotChunkSpec {
                base_wire: 2,
                log_width: LOG,
            }],
            forward_schedule: (0..WIDTH)
                .map(|hint_idx| BitSliceOp::Hint {
                    dst: hint_idx + 2,
                    hint_idx,
                })
                .collect(),
        }],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    }
}
