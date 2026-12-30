//! Both privacy modes compute the same stage-1 images, and the
//! constant-time one does the same work whatever the witness holds.
use super::packed_tests::sample;
use super::*;
use crate::pcs::ops;

fn key() -> &'static spliff_verify::pcs::PcsKey {
    spliff_verify::pcs::PcsKey::universal()
}

#[test]
fn dense_images_match_byte_tables() {
    let coeff = stage1_key(key());
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    // Below and above the 32 columns where the block commitment changes
    // kernels, a full key block, and a second block of eight columns.
    for (stride, rows) in [(1, 1), (19, 5), (322, 17), (S1_BLOCK, 3), (S1_BLOCK + 8, 2)] {
        let mut words: Vec<u64> = (0..rows * stride).map(|_| next()).collect();
        // A row of all ones reaches the largest sums. Keep a zero word,
        // a single low bit and a single high bit in the first row.
        words[(rows - 1) * stride..].fill(u64::MAX);
        if rows > 1 {
            words[..3].copy_from_slice(&[0, 1, 1 << 63]);
        }
        let blocks = stride.div_ceil(S1_BLOCK);
        let mut images = vec![[0; PM60_D]; blocks * S1_RANK * rows];
        dense_images(key(), &words, stride, rows, &mut images);
        for (i, plane) in images.chunks_exact(rows).enumerate() {
            let start = i / S1_RANK * S1_BLOCK;
            let cols = S1_BLOCK.min(stride - start);
            let a = &coeff[i % S1_RANK * S1_BLOCK..][..cols];
            let mut want = vec![[0; PM60_D]; rows];
            m4r_commit_tile(a, &words, stride, start, &mut want);
            assert_eq!(plane, want, "stride {stride}, plane {i}");
        }
    }
}

// 65 wires pack several panels into one row, 513 wires take nine words,
// and 33,000 wires need a second key block.
const WIDTHS: [u32; 3] = [65, 513, 33_000];
const ROWS: [usize; 3] = [5000, 9, 70];

#[test]
fn privacy_modes_compute_the_same_images() {
    let key = key();
    sample(&WIDTHS, &ROWS, |pw| {
        assert!(pw.fl.c_pack[0] > 1 && pw.fl.sb_cnt[2] == 2);
        for sparse in [false, true] {
            if sparse {
                for table in &mut pw.tables {
                    for (i, word) in table.iter_mut().enumerate() {
                        if i % 3 != 0 || (64..4096).contains(&i) {
                            *word = 0;
                        }
                    }
                }
            }
            let tables = pw.compute_images(key, PrivacyMode::ZkStructuralZeroSkip);
            assert!(tables.iter().flatten().any(|ring| *ring != [0; PM60_D]));
            assert!(pw.compute_images(key, PrivacyMode::ZkConstantTime) == tables);
        }
    });
}

#[test]
fn privacy_modes_agree_across_a_byte_table_tile() {
    sample(&[65], &[2049], |pw| {
        let mut fl = pw.fl.clone();
        fl.c_pack[0] = 1;
        let witness = PackedWitness {
            s: pw.s,
            l: pw.l,
            fl: &fl,
            tables: std::mem::take(&mut pw.tables),
            link_map: None,
        };
        assert!(fl.c_panels(0) * fl.k > 2048);
        let tables = witness.compute_images(key(), PrivacyMode::ZkStructuralZeroSkip);
        assert!(witness.compute_images(key(), PrivacyMode::ZkConstantTime) == tables);
    });
}

#[test]
fn constant_time_images_do_the_same_work_on_zero_words() {
    let key = key();
    sample(&WIDTHS, &ROWS, |pw| {
        let work = |pw: &PackedWitness<'_>, mode| {
            ops::count(|| {
                pw.compute_images(key, mode);
            })
            .1[3]
        };
        let ct = PrivacyMode::ZkConstantTime;
        let skip = PrivacyMode::ZkStructuralZeroSkip;
        let (dense, dense_skip) = (work(pw, ct), work(pw, skip));
        let words: usize = (0..WIDTHS.len())
            .map(|t| pw.fl.c_panels(t) * pw.fl.k * pw.fl.w_rings[t] * pw.fl.c_pack[t])
            .sum();
        assert_eq!(dense, words as u64);
        assert_ne!(dense_skip, 0);
        for table in &mut pw.tables {
            table.fill(0);
        }
        assert_eq!(work(pw, ct), dense);
        // The counter does see a skip: the byte tables touch no zero word.
        assert_eq!(work(pw, skip), 0);
    });
}
