//! Import packed device rows without materializing scalar wire assignments.
use super::{word_slice, Matrix, ProveError};
use crate::binary::{linear_zero, transpose, virtual_bits};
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
                if planes[0] != 0 || planes[1] != live {
                    return Err(ProveError::InvalidRow);
                }
                for c in &self.l.chunks[t] {
                    let base = c.base_wire as usize;
                    let mut seen = 0;
                    let mut dup = 0;
                    for &bits in &planes[base..][..1 << c.log_width] {
                        dup |= seen & bits;
                        seen |= bits;
                    }
                    if seen != live || dup != 0 {
                        return Err(ProveError::InvalidRow);
                    }
                }
                for &(_, c, limit) in self.l.windows.iter().filter(|x| x.0 == t) {
                    let base = c.base_wire as usize;
                    if planes[base..][limit..1 << c.log_width]
                        .iter()
                        .any(|&x| x != 0)
                    {
                        return Err(ProveError::InvalidRow);
                    }
                }
                let valid = |g: &spliff_core::srel::SparseRow| {
                    if g.is_linear() {
                        linear_zero(g, planes)
                    } else {
                        virtual_bits(g, planes, |_| {}).is_some()
                    }
                };
                // Small device batches can still contain very wide circuits.
                let ok = if rows < 256 && spec.constraints.len() >= 4096 {
                    spec.constraints.par_iter().all(valid)
                } else {
                    spec.constraints.iter().all(valid)
                };
                ok.then_some(()).ok_or(ProveError::InvalidRow)
            },
        )
    }
}

#[test]
fn traced_rows_match_scalar_matrix_at_unaligned_boundaries() {
    use super::{write_row, Layout};
    use spliff_core::{srel::SparseRow, OneHotChunkSpec, SrelBundle, TableSpec};
    const N: usize = 267;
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
    let layout = Layout::new(&bundle, vec![1, N], &statement).unwrap();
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
}
