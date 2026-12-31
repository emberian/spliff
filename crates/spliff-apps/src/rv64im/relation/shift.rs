//! A one-hot multiplier shifts every operand limb by the same distance.
//! For right shifts use the multiplier 2^(n-1-s) and read at bit n-1.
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

    // Each product fits in 56 bits. Discard tiles wholly outside the
    // output window. The final one-bit tile supplies the sign fill.
    fn tiles(self) -> impl Iterator<Item = (u32, u32, u32)> {
        (0..self.width).step_by(32).flat_map(move |b| {
            (0..self.width)
                .step_by(24)
                .filter_map(move |a| {
                    let bits = 24.min(self.width - a);
                    (a + b < self.start + self.width && a + b + bits + 31 > self.start)
                        .then_some((a, b, bits))
                })
                .chain(self.signed.then_some((self.width - 1, b, 1)))
        })
    }

    pub fn hints(self) -> u32 {
        self.width + self.tiles().map(|(_, _, n)| n + 32).sum::<u32>()
    }

    pub fn write(self, r: &mut Row, x: u64, y: u64) {
        let power = 1u64 << (self.start ^ (y as u32 & (self.width - 1)));
        r.put(power, self.width as usize);
        for (a, b, n) in self.tiles() {
            let limb = x >> a & ((1 << n) - 1);
            r.put(limb * (power >> b & 0xffff_ffff), (n + 32) as usize);
        }
    }

    pub fn constrain(
        self,
        t: &mut TableSpec,
        x: u32,
        y: Word,
        z: u32,
        base: u32,
        table: u16,
        links: &mut Vec<WireLink>,
    ) -> Word {
        let result = bits(z);
        // The active position is s for left shifts and its complement
        // for right shifts. Higher register bits are architecturally ignored.
        t.onehot_chunks.push(OneHotChunkSpec {
            base_wire: base,
            log_width: self.width.ilog2() as u8,
        });
        for k in 0..self.width.ilog2() {
            linear(
                t,
                (0..self.width)
                    .filter(|i| (i ^ self.start) >> k & 1 != 0)
                    .map(|i| (base + i, 1))
                    .chain([(y[k as usize], -1)]),
            );
        }
        let mut out = base + self.width;
        let mut rows = result[..self.width as usize]
            .iter()
            .map(|&r| vec![(r, -1)])
            .collect::<Vec<_>>();
        for (a, b, n) in self.tiles() {
            links.push(WireLink::Product {
                table,
                a: x + a,
                b: base + b,
                out,
                a_bits: n as u8,
                b_bits: 32,
            });
            // Only one power limb is nonzero. Shifted operand limbs
            // have disjoint support, as does the sign extension above
            // position n-1-s. Each column sum is therefore a bit.
            for (i, row) in rows.iter_mut().enumerate() {
                let i = i as u32;
                if n == 1 {
                    row.extend((0..i.saturating_sub(b).min(32)).map(|j| (out + j, 1)));
                } else if let Some(j) = (self.start + i).checked_sub(a + b) {
                    if j < n + 31 {
                        row.push((out + j, 1));
                    }
                }
            }
            out += n + 32;
        }
        assert_eq!(out, base + self.hints());
        t.constraints
            .extend(rows.into_iter().map(SparseRow::linear));
        result
    }
}
