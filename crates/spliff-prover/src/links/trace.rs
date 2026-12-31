//! Populate the shared matrix from packed host or device rows.
use super::{word_slice, Matrix, ProveError};
use crate::binary::transpose;
use crate::stage1::{statement_word, trace_stride};
use rayon::prelude::*;
use zeroize::Zeroizing;

// Source groups have 256-bit alignment. A row within a group and its
// destination in a matrix column may both start in the middle of a word.
fn copy_row(col: &mut [u64], dst: usize, words: &[u32], src: usize, width: usize) {
    let shift = dst % 64;
    let right = src % 32;
    let mut carry = 0;
    let n = width.div_ceil(64);
    let col = &mut col[dst / 64..];
    for (i, slot) in col[..n].iter_mut().enumerate() {
        let start = src / 32 + 2 * i;
        let mut v =
            u64::from(words[start]) | (u64::from(words.get(start + 1).copied().unwrap_or(0)) << 32);
        if right != 0 {
            v = (v >> right)
                | (u64::from(words.get(start + 2).copied().unwrap_or(0)) << (64 - right));
        }
        if i + 1 == n && width % 64 != 0 {
            v &= (1 << (width % 64)) - 1;
        }
        *slot |= carry | (v << shift);
        if shift != 0 {
            carry = v >> (64 - shift);
        }
    }
    if shift + width > n * 64 {
        col[n] |= carry;
    }
}

impl Matrix<'_> {
    pub(super) fn host_trace(
        &mut self,
        t: usize,
        stream: &dyn crate::TableInputStream,
        statement: &[u8],
        public: usize,
    ) -> Result<(), ProveError> {
        let spec = &self.s.tables[t];
        let trace = crate::stage1::Trace {
            spec,
            layout: self.l,
            table: t,
            statement,
            public,
        };
        let width = spec.num_wires as usize;
        let stride = width.div_ceil(64);
        let k = self.l.k;
        let total = self.l.n[t];
        let batch = (1_048_576 / stride)
            .clamp(64, 4096)
            .next_multiple_of(k)
            .min(total);
        let mut buffer = Zeroizing::new(vec![0; batch * stride]);
        for start in (0..total).step_by(batch) {
            let count = batch.min(total - start);
            let rows = &mut buffer[..count * stride];
            trace.evaluate(stream, start, rows)?;
            // The slab begins on a panel boundary. Every output word,
            // including shared boundaries, belongs to just one worker.
            let write = |(a, col): (usize, &mut Vec<u64>)| {
                for r in (a..count).step_by(k) {
                    let dst = self.l.offsets[t] + (start + r) / k * width;
                    let src = &rows[r * stride..][..stride];
                    let shift = dst % 64;
                    let col = &mut col[dst / 64..];
                    if shift == 0 {
                        col[..stride].copy_from_slice(src);
                    } else {
                        let mut carry = 0;
                        for (slot, &v) in col.iter_mut().zip(src) {
                            *slot |= carry | (v << shift);
                            carry = v >> (64 - shift);
                        }
                        if shift + width > stride * 64 {
                            col[stride] |= carry;
                        }
                    }
                }
            };
            if rows.len() >= 8192 {
                self.w.par_iter_mut().enumerate().for_each(write);
            } else {
                self.w.iter_mut().enumerate().for_each(write);
            }
        }
        Ok(())
    }

    pub(super) fn import_trace(
        &mut self,
        t: usize,
        range: std::ops::Range<usize>,
        pack: usize,
        words: &[u32],
        statement: &[u8],
        public: usize,
    ) -> Result<(), ProveError> {
        let spec = &self.s.tables[t];
        let width = spec.num_wires as usize;
        let ties = spec.public_ties as usize;
        let rows = range.len();
        let first = range.start;
        let k = self.l.k;
        let offset = self.l.offsets[t];
        if range.end > self.l.n[t] {
            return Err(ProveError::Layout);
        }
        let stride = trace_stride(width, rows, pack, words)?;

        // Give each worker exclusive ownership of whole columns, including
        // words shared between panels and between neighboring tables.
        self.w.par_iter_mut().enumerate().try_for_each(|(a, col)| {
            let r0 = (a + k - first % k) % k;
            for r in (r0..rows).step_by(k) {
                let dst = offset + (first + r) / k * width;
                let src = r / pack * stride * 32 + r % pack * width;
                copy_row(col, dst, words, src, width);
                for i in (0..ties).step_by(64) {
                    let len = (ties - i).min(64);
                    let expected = statement_word(statement, public + r * ties + i, len);
                    if word_slice(col, dst + 2 + i, len) != expected {
                        return Err(ProveError::InvalidRow);
                    }
                }
            }
            Ok(())
        })?;

        // Transpose the actual stored bits. Zero lanes in the last tile
        // satisfy homogeneous equations and are excluded from one-hot sums.
        (0..rows.div_ceil(64)).into_par_iter().try_for_each_init(
            || Zeroizing::new(vec![0u64; width]),
            |planes, block| {
                let start = first + block * 64;
                let len = (range.end - start).min(64);
                let live = u64::MAX >> (64 - len);
                let mut sources = [(&[][..], 0); 64];
                for (u, slot) in (start..).zip(&mut sources[..len]) {
                    *slot = (&self.w[u % k], offset + u / k * width);
                }
                for (i, dst) in planes.chunks_mut(64).enumerate() {
                    let mut tile = [0; 64];
                    for (v, &(col, base)) in tile.iter_mut().zip(&sources[..len]) {
                        *v = word_slice(col, base + i * 64, dst.len());
                    }
                    transpose(&mut tile);
                    dst.copy_from_slice(&tile[..dst.len()]);
                }
                crate::stage1::check_planes(spec, self.l, t, planes, live, rows < 256)
            },
        )
    }
}

#[test]
fn traced_rows_match_scalar_matrix_at_unaligned_boundaries() {
    use super::write_row;
    use spliff_core::{srel::SparseRow, OneHotChunkSpec, SrelBundle, TableSpec};
    const N: usize = 4139;
    const WIDTH: usize = 139;
    const TIES: usize = 67;
    let prefix = TableSpec {
        name: "prefix".into(),
        num_wires: 5,
        public_ties: 0,
        num_hints: 0,
        onehot_chunks: vec![],
        constraints: vec![],
        forward_schedule: vec![],
    };
    let spec = TableSpec {
        name: "packed".into(),
        num_wires: WIDTH as u32,
        public_ties: TIES as u32,
        num_hints: 4,
        forward_schedule: {
            use spliff_core::BitSliceOp::*;
            vec![
                And {
                    dst: 69,
                    a: 2,
                    b: 3,
                },
                Xor {
                    dst: 70,
                    a: 4,
                    b: 0,
                },
                Xor {
                    dst: 71,
                    a: 2,
                    b: 69,
                },
                Xor {
                    dst: 138,
                    a: 68,
                    b: 0,
                },
            ]
            .into_iter()
            .chain((0..4).map(|i| Hint {
                dst: 72 + i,
                hint_idx: i,
            }))
            .collect()
        },
        onehot_chunks: vec![OneHotChunkSpec {
            base_wire: 72,
            log_width: 2,
        }],
        constraints: vec![
            SparseRow::product(vec![(69, 1)], 2, 3),
            SparseRow::weighted([(70, 1, 39), (4, -1, 39)]),
            SparseRow::bilinear_product(vec![(71, 1)], vec![(2, 1)], vec![(1, 1), (3, -1)]),
            SparseRow::affine_bit(vec![(78, 2)]),
            SparseRow::linear(vec![(138, 1), (68, -1)]),
        ],
        ..prefix.clone()
    };
    let bundle = SrelBundle {
        name: "trace".into(),
        tables: vec![prefix, spec],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let mut statement = vec![0u8; (N * TIES).div_ceil(8)];
    let rows: Vec<_> = (0..N)
        .map(|u| {
            let mut row = [false; WIDTH];
            row[1] = true;
            for i in 0..TIES {
                let bit = u * TIES + i;
                row[2 + i] = (bit * 29 % 43) < 13;
                statement[bit / 8] |= u8::from(row[2 + i]) << (bit % 8);
            }
            row[69] = row[2] & row[3];
            row[70] = row[4];
            row[71] = row[2] & !row[3];
            row[72 + u % 4] = true;
            row[138] = row[68];
            assert!(bundle.tables[1].check_assignment(&row));
            row
        })
        .collect();
    let layout = crate::links::test_layout(&bundle, &[1, N], &statement);
    let mut actual = Matrix::new(&bundle, &layout);
    let mut expected = Matrix::new(&bundle, &layout);
    actual.w[0][0] = 2;
    expected.w[0][0] = 2;
    for (range, pack) in [(0..17, 3), (17..202, 64), (202..N, 7)] {
        let stride = (WIDTH * pack).div_ceil(256) * 8;
        let mut words = vec![u32::MAX; range.len().div_ceil(pack) * stride];
        let src = |r: usize| r / pack * stride * 32 + r % pack * WIDTH;
        for (r, u) in range.clone().enumerate() {
            let dst = expected.index(1, u);
            write_row(&mut expected.w[u % layout.k], dst, &rows[u]);
            for (bit, &v) in (src(r)..).zip(&rows[u]) {
                words[bit / 32] ^= u32::from(!v) << (bit % 32);
            }
        }
        let import = |m: &mut Matrix<'_>, w: &[u32]| {
            m.import_trace(1, range.clone(), pack, w, &statement, range.start * TIES)
        };
        import(&mut actual, &words).unwrap();
        assert_eq!(actual.w, expected.w);
        if range.end == N {
            for i in [0, 1, 68, 69, 70, 71, 72, 78, 138] {
                let bit = src(range.len() - 1) + i;
                words[bit / 32] ^= 1 << (bit % 32);
                let mut bad = Matrix::new(&bundle, &layout);
                assert!(matches!(
                    import(&mut bad, &words),
                    Err(ProveError::InvalidRow)
                ));
                words[bit / 32] ^= 1 << (bit % 32);
            }
        }
    }

    struct Inputs<'a>(&'a [[bool; WIDTH]]);
    impl crate::TableInputStream for Inputs<'_> {
        fn total_rows(&self) -> u64 {
            N as u64
        }
        fn fill_batch(&self, start: u64, count: usize, public: &mut [u32], hints: &mut [u32]) {
            for (r, row) in self.0[start as usize..][..count].iter().enumerate() {
                for i in 0..TIES {
                    public[r * TIES.div_ceil(32) + i / 32] |= u32::from(row[2 + i]) << (i % 32);
                }
                for i in 0..4 {
                    hints[i * count.div_ceil(32) + r / 32] |= u32::from(row[72 + i]) << (r % 32);
                }
            }
        }
    }
    assert!(bundle.tables[1].check_schedule());
    let mut host = Matrix::new(&bundle, &layout);
    host.w[0][0] = 2;
    host.host_trace(1, &Inputs(&rows), &statement, 0).unwrap();
    assert_eq!(host.w, expected.w);
    let mut bad = rows;
    bad.last_mut().unwrap()[72..76].fill(true);
    assert!(matches!(
        Matrix::new(&bundle, &layout).host_trace(1, &Inputs(&bad), &statement, 0),
        Err(ProveError::InvalidRow)
    ));
}

#[test]
fn state_words_respect_gaps_and_reject_bad_transitions() {
    use spliff_core::{HotwireLinkSpec, OneHotChunkSpec, SrelBundle, TableSpec};
    let pointer = OneHotChunkSpec {
        base_wire: 200,
        log_width: 1,
    };
    let s = SrelBundle {
        name: "state".into(),
        tables: vec![TableSpec {
            name: "cycle".into(),
            num_wires: 202,
            public_ties: 0,
            num_hints: 0,
            onehot_chunks: vec![pointer.clone()],
            constraints: vec![],
            forward_schedule: vec![],
        }],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: Some(HotwireLinkSpec {
            regions: vec![(
                0,
                vec![pointer],
                (2..67).chain(70..73).collect(),
                (130..198).collect(),
            )],
            virtual_reads: vec![],
            bindings: vec![],
        }),
    };
    let l = crate::links::test_layout(&s, &[2], &[]);
    let mut m = Matrix::new(&s, &l);
    let valid = |m: &Matrix<'_>| {
        super::check_hotwire(
            &s,
            &l,
            |t, u, p| m.address(t, u, p),
            |t, u, w, n| word_slice(&m.w[u], m.index(t, u) + w, n),
        )
    };
    let set = |m: &mut Matrix<'_>, u: usize, w: usize| {
        let i = m.index(0, u) + w;
        m.w[u][i / 64] ^= 1 << (i % 64);
    };
    set(&mut m, 0, 200);
    set(&mut m, 1, 201);
    set(&mut m, 1, 68);
    assert!(valid(&m).is_some());
    for (a, b) in [(130, 2), (193, 65), (194, 66), (195, 70), (197, 72)] {
        set(&mut m, 0, a);
        assert!(valid(&m).is_none());
        set(&mut m, 1, b);
        assert!(valid(&m).is_some());
    }
    set(&mut m, 1, 201);
    set(&mut m, 1, 200);
    assert!(valid(&m).is_none());
}

#[test]
fn identity_hint_rows_ignore_padding_but_check_live_wires() {
    use spliff_core::{srel::SparseRow, BitSliceOp, SrelBundle, TableSpec};
    struct Packed(Vec<u64>);
    impl crate::TableInputStream for Packed {
        fn total_rows(&self) -> u64 {
            65
        }
        fn packed_words(&self) -> Option<&[u64]> {
            Some(&self.0)
        }
        fn fill_batch(&self, _: u64, _: usize, _: &mut [u32], _: &mut [u32]) {
            panic!("identity hint path should use packed words");
        }
    }
    let bundle = SrelBundle {
        name: "identity".into(),
        tables: vec![TableSpec {
            name: "port".into(),
            num_wires: 67,
            public_ties: 0,
            num_hints: 65,
            onehot_chunks: vec![],
            forward_schedule: (0..65)
                .map(|i| BitSliceOp::Hint {
                    dst: 2 + i,
                    hint_idx: i,
                })
                .collect(),
            constraints: vec![SparseRow::linear(vec![(2, 1), (66, -1)])],
        }],
        shout_roms: vec![],
        twist_memories: vec![],
        hotwire: None,
    };
    let l = crate::links::test_layout(&bundle, &[65], &[]);
    let mut input = Packed(
        (0u64..65)
            .flat_map(|i| [i, (u64::MAX - 1) | (i & 1)])
            .collect(),
    );
    let mut m = Matrix::new(&bundle, &l);
    m.host_trace(0, &input, &[], 0).unwrap();
    for u in 0..65 {
        assert_eq!(word_slice(&m.w[u % l.k], m.index(0, u) + 2, 64), u as u64);
        assert_eq!(m.wire_bit(0, u, 66), (u & 1) as u8);
    }
    *input.0.last_mut().unwrap() ^= 1;
    assert!(matches!(
        Matrix::new(&bundle, &l).host_trace(0, &input, &[], 0),
        Err(ProveError::InvalidRow)
    ));
}
