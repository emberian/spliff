//! Keep only live source rows. C uses signed i16 planes and Z needs
//! two signed bytes per value, with a zero suffix in the last word.
//! Layout padding outside live rectangles stays implicit.
use super::*;

// Both conversions below are exact over the full balanced digit range.
const _: () = assert!(spliff_verify::pcs::DIGIT_SHIFT <= 1 << 15);
const _: () = assert!(Z_HALF <= 128 && Z_BASE as i64 - Z_HALF <= 128);

pub(super) type Image = [[i16; PM60_D]; PCS_DIGITS];

pub(super) fn split_images(images: Vec<Vec<Ring60>>) -> Vec<Vec<Image>> {
    images
        .into_iter()
        .map(|table| {
            table
                .into_par_iter()
                .map(|ring| {
                    let mut planes = [[0; PM60_D]; PCS_DIGITS];
                    for (c, value) in ring.into_iter().enumerate() {
                        for (plane, digit) in planes.iter_mut().zip(decomp_u60(value)) {
                            plane[c] = digit as i16;
                        }
                    }
                    planes
                })
                .collect()
        })
        .collect()
}

pub(super) fn c_ring(fl: &FoldedLayout, images: &[Vec<Image>], i: usize) -> [i32; PM60_D] {
    for (t, seg) in fl.c_segs.iter().enumerate() {
        let rel = i.wrapping_sub(seg.offset);
        if rel >= seg.len {
            continue;
        }
        let stride = fl.c_stride(t);
        let plane = rel / stride;
        let idx = rel % stride;
        let sb = idx / fl.k % fl.sb_pad[t];
        let p = idx / fl.k / fl.sb_pad[t];
        if sb >= fl.sb_cnt[t] || p >= fl.c_panels(t) {
            break;
        }
        // A missing row inside a live commitment uses the balanced
        // digits of zero. Outside that rectangle the polynomial is zero.
        let u = ((sb * S1_RANK + plane / PCS_DIGITS) * fl.c_panels(t) + p) * fl.k + idx % fl.k;
        return images[t][u][plane % PCS_DIGITS].map(i32::from);
    }
    [0; PM60_D]
}

type ZRing = [[i8; PM60_D]; 2 * TAU];

pub(super) struct ZDigits {
    words: usize,
    rings: Vec<ZRing>,
}

impl ZDigits {
    pub fn new(z: &[Row], nw: usize) -> Option<Self> {
        let words = nw.div_ceil(PM60_D);
        let count = (z.len() / nw).checked_mul(words)?;
        let mut rings = vec![[[0; PM60_D]; 2 * TAU]; count];
        rings
            .par_iter_mut()
            .enumerate()
            .try_for_each(|(i, ring)| {
                let p = i / words;
                let start = p * nw + i % words * PM60_D;
                for (c, row) in z[start..(start + PM60_D).min((p + 1) * nw)]
                    .iter()
                    .enumerate()
                {
                    for (pair, &value) in ring.as_chunks_mut::<2>().0.iter_mut().zip(row) {
                        let [lo, hi] = decomp_z_181(value)?;
                        pair[0][c] = lo as i8;
                        pair[1][c] = hi as i8;
                    }
                }
                Some(())
            })?;
        Some(Self { words, rings })
    }

    pub fn ring(&self, panel: usize, word: usize) -> Option<&ZRing> {
        if word >= self.words {
            return None;
        }
        self.rings.get(panel * self.words + word)
    }
}

pub(super) fn z_ring(fl: &FoldedLayout, z: &[ZDigits], i: usize) -> [i32; PM60_D] {
    for (t, seg) in fl.z_segs.iter().enumerate() {
        let rel = i.wrapping_sub(seg.offset);
        if rel >= seg.len {
            continue;
        }
        let row = rel / fl.w_pad_rings[t];
        let p = row % fl.p_pad[t];
        if let Some(ring) = z[t].ring(p, rel % fl.w_pad_rings[t]) {
            return ring[row / fl.p_pad[t]].map(i32::from);
        }
        break;
    }
    [0; PM60_D]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_digits_reject_overflow_and_pad_only_missing_wires() {
        let nw = 65;
        let mut z = vec![[0; TAU]; 2 * nw];
        z[0][0] = -16380;
        z[nw * 2 - 1][TAU - 1] = 16380;
        let digits = ZDigits::new(&z, nw).unwrap();
        assert_eq!(digits.ring(0, 0).unwrap()[0][0], -90);
        assert_eq!(digits.ring(0, 0).unwrap()[1][0], -90);
        let last = digits.ring(1, 1).unwrap();
        assert_eq!(last[2 * TAU - 1][0], 90);
        assert!(last.iter().all(|r| r[1..].iter().all(|&v| v == 0)));
        assert!(digits.ring(0, 2).is_none());
        assert!(digits.ring(2, 0).is_none());
        for bad in [-16381, 16381] {
            z[nw][1] = bad;
            assert!(ZDigits::new(&z, nw).is_none());
        }
    }
}
