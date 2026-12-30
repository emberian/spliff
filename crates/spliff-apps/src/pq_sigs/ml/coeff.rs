//! Canonical coefficient representatives and FIPS 204 Decompose/UseHint.
use super::*;

const ALPHA: i64 = (Q - 1) / 44;
const HALF: i64 = ALPHA / 2;
pub(super) const Z: u32 = 2;
pub(super) const W: u32 = Z + 23;
pub(super) const HINT: u32 = W + 23;
pub(super) const W1: u32 = HINT + 1;
const PLUS: u32 = W1 + 6;
const MINUS: u32 = PLUS + 18;
const NEG: u32 = MINUS + 18;
const Z_BAR: u32 = NEG + 1;
const W_BAR: u32 = Z_BAR + 23;
const RAW: u32 = W_BAR + 23;
const RAW_BAR: u32 = RAW + 6;
const WRAP: u32 = RAW_BAR + 6;
const OFFSET: u32 = WRAP + 1;
const OFFSET_BAR: u32 = OFFSET + 18;
const SIGNED: u32 = OFFSET_BAR + 18;
const UP: u32 = SIGNED + 18;
const W1_BAR: u32 = UP + 1;
const ADJUST: u32 = W1_BAR + 6;

pub(super) fn spec() -> TableSpec {
    let mut t = table("az_minus_ct1", ADJUST + 2 - 2);
    for (a, b, width, sum) in [
        (PLUS, MINUS, 18, 2 * MAX_Z),
        (Z, Z_BAR, 23, Q - 1),
        (W, W_BAR, 23, Q - 1),
        (RAW, RAW_BAR, 6, 43),
        (OFFSET, OFFSET_BAR, 18, ALPHA - 1),
        (W1, W1_BAR, 6, 43),
    ] {
        equation(&mut t, &[(a, width, 1), (b, width, 1)], -sum);
    }
    equation(&mut t, &[(Z, 23, 1), (PLUS, 18, -1), (NEG, 1, -Q)], MAX_Z);
    // Divide w + gamma2 - 1 by alpha. The quotient is 0..44.
    // Only 44 wraps, and Q = 44*alpha + 1 shifts its low part by -1.
    equation(
        &mut t,
        &[
            (W, 23, 1),
            (RAW, 6, -ALPHA),
            (WRAP, 1, 1 - Q),
            (OFFSET, 18, -1),
        ],
        HALF - 1,
    );
    for k in 0..6 {
        t.constraints
            .push(SparseRow::product(vec![], WRAP, RAW + k));
    }
    // SIGNED = 2^17 + low - 1, so the top bit tests low > 0 strictly.
    equation(
        &mut t,
        &[(SIGNED, 18, 1), (OFFSET, 18, -1), (WRAP, 1, 1)],
        HALF - (1 << 17),
    );
    t.constraints
        .push(SparseRow::product(vec![(UP, 1)], HINT, SIGNED + 17));
    // W1 = RAW + 2*UP - HINT + 44*(ADJUST-1). The two range checks
    // uniquely select the representative and the adjustment.
    equation(
        &mut t,
        &[
            (W1, 6, 1),
            (RAW, 6, -1),
            (UP, 1, -2),
            (HINT, 1, 1),
            (ADJUST, 2, -44),
        ],
        44,
    );
    t
}

fn decompose(w: i64, hint: bool) -> (i64, i64, i64, i64) {
    let q = (w + HALF - 1) / ALPHA;
    let raw = q % 44;
    let low = w - raw * ALPHA - (q / 44) * Q;
    let adjusted = raw
        + if !hint {
            0
        } else if low > 0 {
            1
        } else {
            -1
        };
    (q, low, adjusted.rem_euclid(44), 1 - adjusted.div_euclid(44))
}

pub(super) fn high(w: i64, hint: bool) -> i64 {
    decompose(w, hint).2
}

pub(super) fn write(row: &mut Row, z: i64, w: i64, hint: bool) {
    let (q, low, hi, adjust) = decompose(w, hint);
    let offset = (w + HALF - 1) % ALPHA;
    let residue = z.rem_euclid(Q);
    for (value, width) in [
        (residue, 23),
        (w, 23),
        (hint as i64, 1),
        (hi, 6),
        (MAX_Z + z, 18),
        (MAX_Z - z, 18),
        ((z < 0) as i64, 1),
        (Q - 1 - residue, 23),
        (Q - 1 - w, 23),
        (q % 44, 6),
        (43 - q % 44, 6),
        (q / 44, 1),
        (offset, 18),
        (ALPHA - 1 - offset, 18),
        ((1 << 17) + low - 1, 18),
        ((hint && low > 0) as i64, 1),
        (43 - hi, 6),
        (adjust, 2),
    ] {
        row.put(value as u64, width);
    }
}
