//! Canonical coefficient representatives and FIPS 204 Decompose/UseHint.
use super::*;

const ALPHA: i64 = (Q - 1) / 44;
const HALF: i64 = ALPHA / 2;
const _: () = assert!(HALF == 93 << 10 && Q - 1 == 1023 << 13);

// Keep the externally linked fields contiguous across a block.
pub(super) const LANES: u32 = 64;
pub(super) const ROWS: usize = 1024 / LANES as usize;
pub(super) const Z: u32 = 2;
pub(super) const W: u32 = Z + 23 * LANES;
pub(super) const HINT: u32 = W + 23 * LANES;
pub(super) const W1: u32 = HINT + LANES;
const AUX: u32 = W1 + 6 * LANES;
const WIDTH: u32 = 17 + 17 + 8 + 6 + 6 + 1 + 17 + 7 + 1 + 1 + 1 + 4 + 2;

// W <= 1023*8192 iff all ten high bits being set implies all thirteen
// low bits are zero. This score fits in one byte, including its slack.
pub(super) fn canonical(t: &mut TableSpec, w: u32, slack: u32) {
    let mut terms = vec![(slack, 8, 1)];
    terms.extend((0..23).map(|j| (w + j, 1, if j < 13 { 1 } else { 13 })));
    equation(t, &terms, -130);
}

pub(super) fn slack(w: i64) -> i64 {
    130 - i64::from((w & 8191).count_ones() + 13 * (w >> 13).count_ones())
}

pub(super) fn spec() -> TableSpec {
    let mut t = table("az_minus_ct1", AUX + WIDTH * LANES - 2);
    for i in 0..LANES {
        let (z, w, hint, hi) = (Z + 23 * i, W + 23 * i, HINT + i, W1 + 6 * i);
        let d = AUX + WIDTH * i;
        let raw = d + 42;
        let wrap = raw + 12;
        let rem = wrap + 1;
        let pos = rem + 24;
        let up = pos + 1;
        // Z is either D in [0, MAX_Z] or Q-MAX_Z+D with D < MAX_Z.
        // The top bit selects the disjoint interval and excludes Q itself.
        equation(
            &mut t,
            &[(z, 23, 1), (z + 22, 1, MAX_Z - Q), (d, 17, -1)],
            0,
        );
        equation(
            &mut t,
            &[(d, 17, 1), (d + 17, 17, 1), (z + 22, 1, 1)],
            -MAX_Z,
        );
        canonical(&mut t, w, d + 34);

        // w + HALF - 1 = (raw + 44*wrap)*ALPHA + pos*HALF + rem.
        // A wrapped quotient forces raw=0. Only the top seven bits
        // of rem need a bound since HALF is a multiple of 1024.
        equation(&mut t, &[(raw, 6, 1), (raw + 6, 6, 1), (wrap, 1, 43)], -43);
        equation(&mut t, &[(rem + 10, 7, 1), (rem + 17, 7, 1)], -92);
        equation(
            &mut t,
            &[
                (w, 23, 1),
                (raw, 6, -ALPHA),
                (wrap, 1, 1 - Q),
                (pos, 1, -HALF),
                (rem, 17, -1),
            ],
            HALF - 1,
        );

        // In the wrapped interval w <= Q-1 forces pos=0. Else pos
        // is precisely low > 0, including both rounding ties.
        // The carry of hint+pos is the increment flag.
        linear(&mut t, [(hint, 1), (pos, 1), (up, -2), (up + 1, -1)]);
        equation(&mut t, &[(hi + 2, 4, 1), (up + 2, 4, 1)], -10);
        equation(
            &mut t,
            &[
                (hi, 6, 1),
                (raw, 6, -1),
                (up, 1, -2),
                (hint, 1, 1),
                (up + 6, 2, -44),
            ],
            44,
        );
    }
    t
}

fn decompose(w: i64, hint: bool) -> (i64, i64, i64, i64) {
    let q = (w + HALF - 1) / ALPHA;
    let offset = (w + HALF - 1) % ALPHA;
    let adjusted = q % 44
        + if !hint {
            0
        } else if offset >= HALF {
            1
        } else {
            -1
        };
    (
        q,
        offset,
        adjusted.rem_euclid(44),
        1 - adjusted.div_euclid(44),
    )
}

pub(super) fn high(w: i64, hint: bool) -> i64 {
    decompose(w, hint).2
}

pub(super) fn write(row: &mut Row, z: &[i64], w: &[i64], hints: &[bool]) {
    for &x in z.iter().chain(w) {
        row.put(x as u64, 23);
    }
    for &h in hints {
        row.put(h as u64, 1);
    }
    for (&x, &h) in w.iter().zip(hints) {
        row.put(high(x, h) as u64, 6);
    }
    for ((&z, &w), &hint) in z.iter().zip(w).zip(hints) {
        let d = z - (z >> 22) * (Q - MAX_Z);
        let (q, offset, hi, adjust) = decompose(w, hint);
        let rem = offset % HALF;
        let pos = offset / HALF;
        for (value, width) in [
            (d, 17),
            (MAX_Z - (z >> 22) - d, 17),
            (slack(w), 8),
            (q % 44, 6),
            (if q == 44 { 0 } else { 43 - q }, 6),
            (q / 44, 1),
            (rem, 17),
            (92 - (rem >> 10), 7),
            (pos, 1),
            (pos & hint as i64, 1),
            (pos ^ hint as i64, 1),
            (10 - (hi >> 2), 4),
            (adjust, 2),
        ] {
            row.put(value as u64, width);
        }
    }
}
