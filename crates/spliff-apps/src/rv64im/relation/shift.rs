//! Shift 32-bit limbs by the low digit, then select a 16-bit offset.
//! Right shifts use the complementary distance and read at bit width - 1.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Shift {
    width: u32,
    start: u32,
    signed: bool,
}

impl Shift {
    pub fn new(tag: u32) -> Option<Self> {
        let f = tag >> 7 & 7;
        if !matches!(tag & 127, 0x33 | 0x3b) || tag & 2048 != 0 || !matches!(f, 1 | 5) {
            return None;
        }
        let width = if tag & 8 != 0 { 32 } else { 64 };
        Some(Self {
            width,
            start: if f == 1 { 0 } else { width - 1 },
            signed: tag & 1024 != 0,
        })
    }

    pub fn write(self, r: &mut Row, x: u64, y: u64) {
        let eff = self.start ^ (y as u32 & (self.width - 1));
        let lo = eff & 15;
        r.put(1 << lo, 16);
        r.put(1 << (eff >> 4), (self.width / 16) as usize);
        for a in (0..self.width).step_by(32) {
            r.put(u64::from(((x >> a) as u32).rotate_left(lo)), 32);
        }
    }

    // A rotated limb packs the low 32 product bits and the spill into
    // 32 hints. For j < lo the rotated bit belongs at j+32, else at j.
    // The link checks all 48 unpacked bits independently of the schedule.
    fn products(
        self,
        t: &mut TableSpec,
        x: u32,
        lo: u32,
        table: u16,
        links: &mut Vec<WireLink>,
    ) -> u32 {
        use BitSliceOp::{And, Hint, Xor};
        let first = t.num_wires;
        let mask = 2 + t.public_ties;
        let rotated = mask + 1;
        for a in (0..self.width).step_by(32) {
            let out = t.num_wires;
            t.num_wires += 48;
            links.push(WireLink::Product {
                table,
                a: x + a,
                b: lo,
                out,
                a_bits: 32,
                b_bits: 16,
            });
            for j in 0..16 {
                // XOR of the one-hot prefix is [lo <= j].
                t.forward_schedule.extend([
                    Xor {
                        dst: mask,
                        a: if j == 0 { 0 } else { mask },
                        b: lo + j,
                    },
                    Hint {
                        dst: rotated,
                        hint_idx: t.num_hints + j,
                    },
                    And {
                        dst: out + j,
                        a: mask,
                        b: rotated,
                    },
                    Xor {
                        dst: out + 32 + j,
                        a: rotated,
                        b: out + j,
                    },
                    Hint {
                        dst: out + 16 + j,
                        hint_idx: t.num_hints + 16 + j,
                    },
                ]);
            }
            t.num_hints += 32;
        }
        first
    }

    // Select bit k of p0 + (p1 << 32). In the overlap, p0 >> 32 is
    // below 2^lo and p1 is divisible by 2^lo. Their sum is a bit in
    // each column, so the XOR needs only scratch and there is no carry.
    fn select(self, t: &mut TableSpec, p: u32, k: u32, selector: u32) -> u32 {
        if self.width == 32 || k < 32 {
            return and(t, selector, p + k);
        }
        let high = p + 48 + (k - 32);
        if k >= 47 {
            return and(t, selector, high);
        }
        let scratch = 2 + t.public_ties;
        let dst = t.num_wires;
        t.num_wires += 1;
        t.forward_schedule.extend([
            BitSliceOp::Xor {
                dst: scratch,
                a: p + k,
                b: high,
            },
            BitSliceOp::And {
                dst,
                a: selector,
                b: scratch,
            },
        ]);
        t.constraints.push(SparseRow::bilinear_product(
            vec![(dst, 1)],
            vec![(selector, 1)],
            vec![(p + k, 1), (high, 1)],
        ));
        dst
    }

    pub fn constrain(
        self,
        t: &mut TableSpec,
        x: u32,
        y: Word,
        z: u32,
        table: u16,
        links: &mut Vec<WireLink>,
    ) -> u32 {
        let groups = self.width / 16;
        let lo = hints(t, 16);
        let hi = hints(t, groups);
        for (base, offset, size) in [(lo, 0, 16), (hi, 4, groups)] {
            t.onehot_chunks.push(OneHotChunkSpec {
                base_wire: base,
                log_width: size.ilog2() as u8,
            });
            for k in 0..size.ilog2() {
                linear(
                    t,
                    (0..size)
                        .filter(|i| (i ^ (self.start >> offset)) >> k & 1 != 0)
                        .map(|i| (base + i, 1))
                        .chain([(y[(offset + k) as usize], -1)]),
                );
            }
        }
        let p = self.products(t, x, lo, table, links);
        let right = self.start != 0;
        let edge = if right {
            p + 48 * (self.width / 32 - 1) + 31
        } else {
            p
        };
        let sign = x + self.width - 1;
        // At width-1+j the product has ended exactly when lo < j.
        // The sign prefix and product bit are therefore disjoint.
        let mut partial = vec![];
        if self.signed {
            partial.extend((0..15).map(|j| (and(t, sign, lo + j), 1)));
        }
        let mut fill = vec![];
        for g in 0..groups {
            // For output 16*g+j the h=g source is the edge bit j.
            // Smaller h on right shifts selects a whole group of fill.
            if self.signed && g > 0 {
                fill.push((and(t, sign, hi + g - 1), -1));
            }
            for j in 0..16 {
                let i = 16 * g + j;
                let mut out = vec![(z + i, 1)];
                out.extend_from_slice(&fill);
                for h in if right { g + 1..groups } else { 0..g } {
                    let k = self.start + i - 16 * h;
                    out.push((self.select(t, p, k, hi + h), -1));
                }
                // Charge the last masked bit directly to the result.
                if self.signed && j > 0 {
                    let mut source = vec![(edge + j, 1)];
                    source.extend_from_slice(&partial[..j as usize]);
                    t.constraints
                        .push(SparseRow::bilinear_product(out, vec![(hi + g, 1)], source));
                } else {
                    t.constraints
                        .push(SparseRow::product(out, hi + g, edge + j));
                }
            }
        }
        lo
    }
}
