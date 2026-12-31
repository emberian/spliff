//! FIPS 204 SampleInBall. The rejection pattern, accepted bytes, signs
//! and shuffle positions are witness data. All rate bytes are visited,
//! including the unused suffix after the 39th acceptance.
use super::*;

const TAU: usize = 39;
const FIRST: usize = 256 - TAU;
// The biased count runs from 25 to 64. Its high bit is the done flag.
const BIAS: usize = 64 - TAU;
const STATE: u32 = 7 + 8 * TAU as u32;
const BEFORE: u32 = 2;
const AFTER: u32 = BEFORE + STATE;
const BYTE: u32 = AFTER + STATE;
const TRACE: u32 = BYTE + RATE;

#[derive(Clone, Copy, zeroize::Zeroize)]
struct Prefix {
    n: usize,
    bytes: [u8; TAU],
}

impl Prefix {
    fn write(self, row: &mut Row) {
        row.put((BIAS + self.n) as u64, 7);
        row.bytes(&self.bytes);
    }

    fn step(&mut self, byte: u8) -> usize {
        let delta = if self.n == TAU {
            255
        } else {
            256 + FIRST + self.n
        } - byte as usize;
        if delta >= 256 {
            self.bytes[self.n] = byte;
            self.n += 1;
        }
        delta
    }
}

#[derive(zeroize::Zeroize)]
struct Block {
    before: Prefix,
    bytes: [u8; 136],
}

#[derive(zeroize::Zeroize)]
pub(super) struct Sample {
    blocks: Vec<Block>,
    choices: [u8; TAU],
    signs: u64,
}

impl Sample {
    pub(super) fn new(states: &mut Vec<State>, seed: &[u8]) -> Self {
        let mut state = shake(states, seed);
        let signs = state[0];
        let mut blocks = Vec::with_capacity(1);
        let mut prefix = Prefix {
            n: 0,
            bytes: [0; TAU],
        };
        loop {
            let mut bytes = from_fn(|i| state[i / 8].to_le_bytes()[i % 8]);
            if blocks.is_empty() {
                // The first lane supplies signs. Eight forced rejections
                // keep the initial and subsequent rate blocks identical.
                bytes[..8].fill(255);
            }
            blocks.push(Block {
                before: prefix,
                bytes,
            });
            for byte in bytes {
                prefix.step(byte);
            }
            if prefix.n == TAU {
                break;
            }
            states.push(state);
            keccak::f1600(&mut state);
        }
        Self {
            blocks,
            choices: prefix.bytes,
            signs,
        }
    }
    pub(super) fn polynomial(&self) -> Poly {
        let mut c = [0; 256];
        for (k, &j) in self.choices.iter().enumerate() {
            let (i, j) = (FIRST + k, j as usize);
            c[i] = c[j];
            c[j] = 1 - 2 * ((self.signs >> k) & 1) as i64;
        }
        c.map(|x| x.rem_euclid(Q))
    }
}

// Route accepted bytes by the low six bits of their pre-increment
// count. In any 2^k consecutive trials, the accepted ranks are consecutive
// and distinct modulo 2^k. Merging adjacent runs therefore never puts two
// live words in a slot. Rejected words (including their tags) are zero.
const SLOTS: usize = 3 * 64;
fn merges(mut visit: impl FnMut(usize, usize, usize)) {
    for level in 0..6 {
        let stride = 1 << level;
        for start in (0..136).step_by(2 * stride) {
            for a in start..start + stride {
                visit(a, a + stride, 13 - level);
            }
        }
    }
}

fn draw_spec() -> TableSpec {
    let mut next = TRACE + 136 * (9 + 7 + 14);
    merges(|_, _, bits| next += 3 * bits as u32);
    let mut t = table("sample_rejection", next - 2);
    let mut slots = [0; SLOTS];
    let mut count = BEFORE;
    next = TRACE;
    for (i, slot) in slots[..136].iter_mut().enumerate() {
        let byte = BYTE + 8 * i as u32;
        let delta = next;
        let accept = delta + 8;
        let after = delta + 9;
        *slot = after + 7;
        next = *slot + 14;
        // Once full, the threshold is -1 and the count remains 64.
        equation(
            &mut t,
            &[
                (delta, 9, 1),
                (byte, 8, 1),
                (count, 7, -1),
                (count + 6, 1, 257),
            ],
            BIAS as i64 - FIRST as i64 - 256,
        );
        equation(&mut t, &[(after, 7, 1), (count, 7, -1), (accept, 1, -1)], 0);
        for bit in 0..14 {
            let src = if bit < 6 { count + bit } else { byte + bit - 6 };
            t.constraints
                .push(SparseRow::product(vec![(*slot + bit, 1)], accept, src));
        }
        count = after;
    }
    equation(&mut t, &[(AFTER, 7, 1), (count, 7, -1)], 0);
    merges(|a, b, bits| {
        let (x, y) = (slots[a], slots[b]);
        let bits = bits as u32;
        let (moved, hi, lo) = (next, next + bits, next + 2 * bits);
        next += 3 * bits;
        for j in 0..bits {
            let u = x + 1 + j;
            let v = if y == 0 { 0 } else { y + 1 + j };
            t.constraints
                .push(SparseRow::product(vec![(moved + j, 1)], x, u));
            t.constraints
                .push(SparseRow::product(vec![(hi + j, 1), (moved + j, -1)], y, v));
            linear(&mut t, [(lo + j, 1), (hi + j, 1), (u, -1), (v, -1)]);
        }
        slots[a] = lo;
        slots[b] = hi;
    });
    assert_eq!(next, t.num_wires);
    for k in 0..TAU {
        let off = 7 + 8 * k as u32;
        let mut terms = vec![(AFTER + off, 8, -1), (BEFORE + off, 8, 1)];
        terms.extend(slots.chunks_exact(64).map(|group| (group[BIAS + k], 8, 1)));
        equation(&mut t, &terms, 0);
    }
    t
}

fn write_draw(row: &mut Row, block: &Block) {
    let mut prefix = block.before;
    prefix.write(row);
    for byte in block.bytes {
        prefix.step(byte);
    }
    prefix.write(row);
    row.bytes(&block.bytes);
    let mut slots = [0u64; SLOTS];
    prefix = block.before;
    for (slot, byte) in slots.iter_mut().zip(block.bytes) {
        let tag = BIAS + prefix.n;
        let delta = prefix.step(byte);
        *slot = if delta >= 256 {
            (u64::from(byte) << 6) | tag as u64
        } else {
            0
        };
        row.put(delta as u64, 9);
        row.put((BIAS + prefix.n) as u64, 7);
        row.put(*slot, 14);
    }
    merges(|a, b, bits| {
        let (x, y) = (slots[a], slots[b]);
        let moved = (x >> 1) * (x & 1);
        slots[b] = moved + (y >> 1) * (y & 1);
        slots[a] = (x >> 1) + (y >> 1) - slots[b];
        row.put(moved, bits);
        row.put(slots[b], bits);
        row.put(slots[a], bits);
    });
}

const SIGNS: u32 = 2;
const INDICES: u32 = SIGNS + TAU as u32;
const POLY: u32 = INDICES + 8 * TAU as u32;
const START: u32 = POLY + 256 * 23;

// Track the location of each of the 39 signed insertions. At step k,
// one old position may move to i = FIRST+k. All other positions stay put.
// Each old position needs one move flag and its new eight-bit address.
const LOCATIONS: u32 = START + (9 * TAU * (TAU + 1) / 2) as u32;
const NEGATIVE: u32 = LOCATIONS + 256 * TAU as u32;
const END: u32 = NEGATIVE + 256 * (TAU / 3) as u32;

fn shuffle_spec() -> TableSpec {
    let mut t = table("sample_in_ball", END - 2);
    let mut base = START;
    let mut positions = [0; TAU];
    for k in 0..TAU {
        let i = (FIRST + k) as u32;
        let choice = INDICES + 8 * k as u32;
        let hit = base + 8;
        equation(&mut t, &[(choice, 8, 1), (base, 8, 1)], -i64::from(i));
        base += 9;
        let mut moves = vec![(hit, -1)];
        let mut selected: [Vec<_>; 8] = from_fn(|bit| vec![(hit, ((i >> bit) & 1) as i8)]);
        for position in &mut positions[..k] {
            let moved = base;
            moves.push((moved, 1));
            let next = base + 1;
            base += 9;
            for (bit, selected) in selected.iter_mut().enumerate() {
                let old = *position + bit as u32;
                let new = next + bit as u32;
                // new = old + moved * (i_bit - old).
                t.constraints.push(SparseRow::bilinear_product(
                    vec![(old, 1), (moved, ((i >> bit) & 1) as i8), (new, -1)],
                    vec![(moved, 1)],
                    vec![(old, 1)],
                ));
                selected.extend([(old, 1), (new, -1)]);
            }
            *position = next;
        }
        linear(&mut t, moves);
        // Summing old - new + hit*i recovers the displaced address.
        for (bit, terms) in selected.into_iter().enumerate() {
            t.constraints.push(SparseRow::bilinear_product(
                terms,
                vec![(hit, 1)],
                vec![(choice + bit as u32, 1)],
            ));
        }
        positions[k] = choice;
    }
    assert_eq!(base, LOCATIONS);

    // All final addresses have the same 256-way domain, including
    // insertions displaced by a later draw.
    for (k, &position) in positions.iter().enumerate() {
        let base_wire = LOCATIONS + 256 * k as u32;
        t.onehot_chunks.push(OneHotChunkSpec {
            base_wire,
            log_width: 8,
        });
        let mut index = vec![(position, 8, -1)];
        index.extend((1..256).map(|j| (base_wire + j, 1, i64::from(j))));
        equation(&mut t, &index, 0);
    }
    // A missed collision cannot disappear. A later move takes at most
    // one insertion out of that slot and replaces it with another. Thus
    // final disjointness forces every required move, including repeats.
    for j in 0..256 {
        let mut occupied = Vec::new();
        let mut value = vec![(POLY + 23 * j, 23, -1)];
        for k in 0..TAU as u32 {
            let wire = LOCATIONS + 256 * k + j;
            occupied.push((wire, 1));
            value.push((wire, 1, 1));
        }
        t.constraints.push(SparseRow::affine_bit(occupied));
        for group in 0..TAU as u32 / 3 {
            let negative = NEGATIVE + 256 * group + j;
            let first = LOCATIONS + 768 * group + j;
            // Negative positions are a subset of this triple.
            t.constraints.push(SparseRow::affine_bit(vec![
                (first, 1),
                (first + 256, 1),
                (first + 512, 1),
                (negative, -1),
            ]));
            value.push((negative, 1, Q - 2));
        }
        equation(&mut t, &value, 0);
    }
    // Within three distinct positions a subset is uniquely determined
    // by its size and sum. For size two, the sum fixes the missing slot.
    for (group, triple) in positions.chunks_exact(3).enumerate() {
        let neg = NEGATIVE + 256 * group as u32;
        let mut count: Vec<_> = (0..256).map(|j| (neg + j, 1)).collect();
        let mut sum: Vec<_> = (1..256).map(|j| (neg + j, 1, i64::from(j))).collect();
        for (offset, &position) in triple.iter().enumerate() {
            let sign = SIGNS + (3 * group + offset) as u32;
            count.push((sign, -1));
            for bit in 0..8 {
                sum.push((and_wire(&mut t, position + bit, sign), 1, -(1 << bit)));
            }
        }
        linear(&mut t, count);
        equation(&mut t, &sum, 0);
    }
    t
}

fn write_shuffle(row: &mut Row, sample: &Sample, c: &Poly) {
    row.put(sample.signs & ((1 << TAU) - 1), TAU);
    row.bytes(&sample.choices);
    for &x in c {
        row.put(x as u64, 23);
    }
    let mut positions = sample.choices;
    for k in 0..TAU {
        let i = (FIRST + k) as u8;
        let choice = positions[k];
        row.put((i - choice).into(), 8);
        let hit = positions[..k]
            .iter()
            .fold(0u8, |hit, &p| hit | u8::from(p == choice));
        row.put(hit.into(), 1);
        for position in &mut positions[..k] {
            let moved = u8::from(*position == choice);
            row.put(moved.into(), 1);
            *position ^= (*position ^ i) & moved.wrapping_neg();
            row.put((*position).into(), 8);
        }
    }
    for &position in &positions {
        row.select(position.into(), 256);
    }
    for (group, triple) in positions.chunks_exact(3).enumerate() {
        let mut negative = [0u64; 4];
        for (offset, &p) in triple.iter().enumerate() {
            let sign = sample.signs >> (3 * group + offset) & 1;
            negative[usize::from(p / 64)] |= sign << (p % 64);
        }
        for word in negative {
            row.put(word, 64);
        }
    }
}

pub(super) fn attach(
    w: &mut Witness,
    records: &Arc<Vec<Record>>,
    params: &[Parameters],
    ntt: u16,
    links: &mut Vec<WireLink>,
) {
    let uniform = params.iter().all(|rec| rec.blocks == params[0].blocks);
    let mut offsets = vec![0usize];
    for rec in params {
        offsets.push(offsets.last().unwrap() + rec.blocks as usize);
    }
    let starts = offsets.clone();
    let trial = record_rows(
        w,
        draw_spec(),
        *offsets.last().unwrap(),
        None,
        records,
        move |records, i, row| {
            let index = if uniform {
                i / starts[1]
            } else {
                starts.partition_point(|&start| start <= i) - 1
            };
            write_draw(row, &records[index].sample.blocks[i - starts[index]]);
        },
    );
    let shuffle = record_rows(
        w,
        shuffle_spec(),
        params.len(),
        None,
        records,
        move |records, i, row| write_shuffle(row, &records[i].sample, &records[i].polys[4]),
    );
    let first_link = links.len();
    for (i, rec) in params.iter().enumerate() {
        let index = i as u32;
        let start = offsets[i] as u32;
        let end = start + rec.blocks;
        links.push(Pin(Port(trial, start, BEFORE), 7, BIAS as u64));
        pin(links, Port(trial, start, BEFORE + 7), &[0; TAU]);
        links.push(Pin(Port(trial, start, BYTE), 64, u64::MAX));
        for j in start..end {
            let skip = if j == start { 64 } else { 0 };
            links.push(Copy(
                Port(KECCAK, rec.first + (j - start), OUT + skip),
                Port(trial, j, BYTE + skip),
                (RATE - skip) as u16,
            ));
            if j + 1 < end {
                links.push(Copy(
                    Port(trial, j, AFTER),
                    Port(trial, j + 1, BEFORE),
                    STATE as u16,
                ));
            }
        }
        links.push(Pin(Port(trial, end - 1, AFTER), 7, 64));
        links.push(Copy(
            Port(trial, end - 1, AFTER + 7),
            Port(shuffle, index, INDICES),
            8 * TAU as u16,
        ));
        links.push(Copy(
            Port(KECCAK, rec.first, OUT),
            Port(shuffle, index, SIGNS),
            TAU as u16,
        ));
        links.push(Copy(
            Port(shuffle, index, POLY),
            Port(ntt, 9 * index + 4, 2),
            256 * 23,
        ));
        if uniform {
            repeat_links(&mut links[first_link..], params.len(), w);
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::rebuild;
    use super::*;

    #[test]
    fn inclusive_threshold_rejections_and_done() {
        let t = draw_spec();
        for n in 0..=TAU {
            let mut block = Block {
                before: Prefix { n, bytes: [0; TAU] },
                bytes: [255; 136],
            };
            block.bytes[0] = (FIRST + n.min(TAU - 1)) as u8;
            block.bytes[135] = 0;
            let mut row = rebuild(&t, |row| write_draw(row, &block));
            assert_eq!(row[(TRACE + 8) as usize], n < TAU);
            row[(TRACE + 8) as usize] ^= true;
            assert!(!t.check_assignment(&row));
        }
    }

    #[test]
    fn shuffle_repeated_positions_and_self_moves() {
        let t = shuffle_spec();
        assert!(t.num_wires <= 32768);
        assert_eq!(t.onehot_chunks.len(), TAU);
        let mut sample = Sample {
            blocks: vec![],
            signs: 0x5555555555,
            choices: [0; TAU],
        };
        for self_moves in [false, true] {
            if self_moves {
                sample.choices = from_fn(|j| (FIRST + j) as u8);
            }
            let c = sample.polynomial();
            assert_eq!(c.iter().filter(|&&x| x != 0).count(), TAU);
            let mut row = rebuild(&t, |row| write_shuffle(row, &sample, &c));
            for j in [SIGNS, INDICES, POLY, START, START + 218, t.num_wires - 1] {
                row[j as usize] ^= true;
                assert!(!t.check_assignment(&row));
                row[j as usize] ^= true;
            }
        }
    }

    #[test]
    fn shuffle_displacements_and_signed_subsets() {
        let t = shuffle_spec();
        // Every draw after the second displaces a previously displaced
        // insertion. Exercise all eight sign patterns of the first triple.
        let mut sample = Sample {
            blocks: vec![],
            signs: 0,
            choices: from_fn(|k| if k < 2 { 3 } else { (FIRST + k - 1) as u8 }),
        };
        for signs in 0..8 {
            sample.signs = signs;
            let c = sample.polynomial();
            rebuild(&t, |r| write_shuffle(r, &sample, &c));
        }
        // Swap two signs, including the negative bitmap and the canonical
        // coefficients. Population alone would accept this assignment.
        sample.signs = 1;
        let mut row = rebuild(&t, |r| write_shuffle(r, &sample, &sample.polynomial()));
        row.swap((NEGATIVE + 255) as usize, (NEGATIVE + 3) as usize);
        for bit in 0..23 {
            row.swap(
                (POLY + 23 * 255 + bit) as usize,
                (POLY + 23 * 3 + bit) as usize,
            );
        }
        assert!(!t.check_assignment(&row));
    }
}
