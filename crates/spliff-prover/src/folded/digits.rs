//! Keep only live source rows. Z uses one i16 or two i8 planes per
//! response, with a zero suffix in the last word.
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

type Single = [[i16; PM60_D]; TAU];
type Split = [[i8; PM60_D]; 2 * TAU];

pub(super) enum Planes<A, B> {
    Single(A),
    Split(B),
}

pub(super) struct ZDigits {
    words: usize,
    rings: Planes<Zeroizing<Vec<Single>>, Zeroizing<Vec<Split>>>,
}

impl ZDigits {
    pub fn new(z: &[Row], nw: usize, digits: usize) -> Option<Self> {
        if nw == 0 || !z.len().is_multiple_of(nw) {
            return None;
        }
        let words = nw.div_ceil(PM60_D);
        let count = (z.len() / nw).checked_mul(words)?;
        let rows = |i: usize| {
            let p = i / words;
            let start = p * nw + i % words * PM60_D;
            z[start..(start + PM60_D).min((p + 1) * nw)]
                .iter()
                .enumerate()
        };
        let rings = match digits {
            1 => {
                let mut rings = Zeroizing::new(vec![[[0i16; PM60_D]; TAU]; count]);
                rings.par_iter_mut().enumerate().try_for_each(|(i, ring)| {
                    for (c, row) in rows(i) {
                        for (plane, &value) in ring.iter_mut().zip(row) {
                            // Even the largest supported single-plane fold fits.
                            if value.unsigned_abs() > 128 * 127 {
                                return None;
                            }
                            plane[c] = value;
                        }
                    }
                    Some(())
                })?;
                Planes::Single(rings)
            }
            2 => {
                let mut rings = Zeroizing::new(vec![[[0i8; PM60_D]; 2 * TAU]; count]);
                rings.par_iter_mut().enumerate().try_for_each(|(i, ring)| {
                    for (c, row) in rows(i) {
                        for (pair, &value) in ring.as_chunks_mut::<2>().0.iter_mut().zip(row) {
                            let [lo, hi] = decomp_z_181(value)?;
                            pair[0][c] = lo as i8;
                            pair[1][c] = hi as i8;
                        }
                    }
                    Some(())
                })?;
                Planes::Split(rings)
            }
            _ => return None,
        };
        Some(Self { words, rings })
    }

    pub fn ring(&self, panel: usize, word: usize) -> Option<Planes<&Single, &Split>> {
        if word >= self.words {
            return None;
        }
        let i = panel.checked_mul(self.words)?.checked_add(word)?;
        match &self.rings {
            Planes::Single(v) => v.get(i).map(Planes::Single),
            Planes::Split(v) => v.get(i).map(Planes::Split),
        }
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
            let d = row / fl.p_pad[t];
            return match ring {
                Planes::Single(v) => v[d].map(i32::from),
                Planes::Split(v) => v[d].map(i32::from),
            };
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
        assert!(ZDigits::new(&z, 0, 1).is_none());
        assert!(ZDigits::new(&z[1..], nw, 2).is_none());
        for (n, limit) in [(1, 16256), (2, 16380)] {
            z[0][0] = -limit;
            z[nw * 2 - 1][TAU - 1] = limit;
            let digits = ZDigits::new(&z, nw, n).unwrap();
            match (digits.ring(0, 0).unwrap(), digits.ring(1, 1).unwrap()) {
                (Planes::Single(a), Planes::Single(b)) => {
                    assert_eq!(a[0][0], -limit);
                    assert_eq!(b[TAU - 1][0], limit);
                    assert!(b.iter().all(|r| r[1..].iter().all(|&v| v == 0)));
                }
                (Planes::Split(a), Planes::Split(b)) => {
                    assert_eq!([a[0][0], a[1][0]], [-90, -90]);
                    assert_eq!(b[2 * TAU - 1][0], 90);
                    assert!(b.iter().all(|r| r[1..].iter().all(|&v| v == 0)));
                }
                _ => unreachable!(),
            }
            assert!(digits.ring(0, 2).is_none());
            assert!(digits.ring(2, 0).is_none());
            assert!(digits.ring(usize::MAX, 0).is_none());
            for bad in [-limit - 1, limit + 1] {
                z[nw][1] = bad;
                assert!(ZDigits::new(&z, nw, n).is_none());
            }
            z[nw][1] = 0;
        }
    }
}
