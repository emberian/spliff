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

// The two hint intervals are the previous rate and the message block.
pub(super) fn operands(state: &State, block: &[u8]) -> [u64; 34] {
    assert_eq!(block.len(), 136);
    let mut words = [0; 34];
    for (j, part) in block.chunks_exact(8).enumerate() {
        words[17 + j] = u64::from_le_bytes(part.try_into().unwrap());
        words[j] = state[j] ^ words[17 + j];
    }
    words
}

// Install the table and its constraint together. SparseRow::bilinear_product
// requires Boolean factors, so 2*a is invalid there. The row sumcheck can
// weight a*b by two while both operands remain physical bits.
pub(super) fn absorb(
    w: &mut Witness,
    links: &mut Vec<WireLink>,
    rows: usize,
    inputs: impl Fn(usize) -> [u64; 34] + Send + Sync + 'static,
) -> u16 {
    let mut t = table("shake256_absorb", 2 * RATE);
    t.num_wires += RATE;
    for j in 0..RATE {
        t.forward_schedule.push(BitSliceOp::Xor {
            dst: XOR + j,
            a: 2 + j,
            b: BLOCK + j,
        });
    }
    let source = Packed::new(rows, &t, move |out| out.generated(&inputs));
    links.push(WireLink::Xor {
        table: w.srel.tables.len().try_into().unwrap(),
        a: 2,
        b: BLOCK,
        out: XOR,
        bits: RATE as u16,
    });
    w.push_linked(t, source, links)
}

#[cfg(test)]
pub(super) fn xor_holds(link: WireLink, rows: &[Vec<Vec<bool>>]) -> bool {
    let WireLink::Xor {
        table, a, b, out, bits,
    } = link
    else {
        unreachable!()
    };
    rows[table as usize].iter().all(|row| {
        (0..u32::from(bits))
            .all(|i| row[(out + i) as usize] == (row[(a + i) as usize] ^ row[(b + i) as usize]))
    })
}

#[test]
fn shake_absorb_xor() {
    use spliff_prover::{links::prove, ProveError};
    use spliff_verify::{links::verify_explicit, VerifierKey};

    let mut w = Witness::new("shake-absorb", &[]);
    let mut bindings = vec![];
    absorb(&mut w, &mut bindings, 4, |i| {
        std::array::from_fn(|j| if i >> (j / 17) & 1 == 1 { u64::MAX } else { 0 })
    });
    w.srel.hotwire = Some(HotwireLinkSpec {
        regions: vec![],
        virtual_reads: vec![],
        bindings,
    });
    let t = &w.srel.tables[0];
    assert_eq!((t.num_hints, t.num_wires), (2176, 3266));
    assert_eq!(t.forward_schedule.len(), 3 * RATE as usize);
    for i in 0..4 {
        let row = crate::tests::check_row(&w, 0, i);
        assert!(row[XOR as usize..].iter().all(|&x| x == (i == 1 || i == 2)));
    }
    crate::tests::check_stage1(&w, 0);
    let key = SrelBundle::decode(&w.srel.encode()).unwrap();
    assert_eq!(key, w.srel);
    let proof = prove(&key, &w.statement, &w.streams()).unwrap();
    assert!(verify_explicit(&VerifierKey::from_srel(key), &w.statement, &proof));

    // Even an incorrect schedule must still satisfy the independent
    // XOR link. Corrupt just the last bit, beyond every other bit range.
    let dst = XOR + RATE - 1;
    w.srel.tables[0].forward_schedule.push(BitSliceOp::Not { dst, a: dst });
    assert!(matches!(
        prove(&w.srel, &w.statement, &w.streams()),
        Err(ProveError::Sumcheck)
    ));
}
