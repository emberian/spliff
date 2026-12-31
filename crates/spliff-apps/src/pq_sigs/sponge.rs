//! SHAKE256 input states and the rate XOR used between permutations.
use super::*;

pub(super) type State = [u64; 25];

pub(super) fn padded(tail: &[u8]) -> [u8; 136] {
    let mut block = [0; 136];
    block[..tail.len()].copy_from_slice(tail);
    block[tail.len()] = 31;
    block[135] |= 128;
    block
}
pub(super) fn shake(states: &mut Vec<State>, message: &[u8]) -> State {
    let blocks = message.chunks_exact(136);
    let last = padded(blocks.remainder());
    let mut s = [0; 25];
    for chunk in blocks.chain([last.as_slice()]) {
        for (lane, b) in s.iter_mut().zip(chunk.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(b.try_into().unwrap());
        }
        states.push(s);
        keccak::f1600(&mut s);
    }
    s
}

pub(super) const RATE: u32 = 1088;
pub(super) const BLOCK: u32 = 2 + RATE;
pub(super) const XOR: u32 = BLOCK + RATE;

// Install the table and its constraint together. SparseRow::bilinear_product
// requires Boolean factors, so 2*a is invalid there. The row sumcheck can
// weight a*b by two while both operands remain physical bits.
pub(super) fn absorb(links: &mut Vec<WireLink>, attach: impl FnOnce(TableSpec) -> u16) -> u16 {
    let mut t = table("shake256_absorb", 2 * RATE);
    t.num_wires += RATE;
    for j in 0..RATE {
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: XOR + j,
            a: 2 + j,
            b: BLOCK + j,
        });
    }
    let table = attach(t);
    links.push(WireLink::Xor {
        table,
        a: 2,
        b: BLOCK,
        out: XOR,
        bits: RATE as u16,
    });
    table
}

#[cfg(test)]
pub(super) fn xor_holds(link: WireLink, rows: &[Vec<Vec<bool>>]) -> bool {
    let WireLink::Xor { table, a, b, out, bits } = link else {
        unreachable!()
    };
    rows[table as usize].iter().all(|row| {
        (0..u32::from(bits)).all(|i| {
            row[(out + i) as usize] == (row[(a + i) as usize] ^ row[(b + i) as usize])
        })
    })
}
