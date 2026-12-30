//! Bearer notes. The secret blinding authorizes spending. Use independent
//! uniformly random openings and deliver them privately. The ledger must
//! authenticate the spent commitment (or anchor) and track nullifiers.
//! The public BLAKE3 keys separate commitments, nullifiers and tree nodes.
use super::*;
use crate::hashes::blake3_keyed_block;
use rayon::prelude::*;
use std::sync::LazyLock;

static NOTE: LazyLock<[u8; 32]> =
    LazyLock::new(|| blake3::derive_key("spliff/note/commitment/v2", &[]));
static NF: LazyLock<[u8; 32]> =
    LazyLock::new(|| blake3::derive_key("spliff/note/nullifier/v2", &[]));
static NODE: LazyLock<[u8; 32]> =
    LazyLock::new(|| blake3::derive_key("spliff/note/parent/v2", &[]));
const DIGEST: u32 = 256;
const PUBLIC: u32 = 4 * DIGEST;
const WIDTH: u32 = DIGEST + 64;
const NOTES: u32 = 2 + PUBLIC;
const CARRY: u32 = NOTES + 3 * WIDTH;
const LEVEL: u32 = 2 * DIGEST + 1;

#[derive(Clone, Copy)]
pub struct Note {
    pub value: u64,
    pub blinding: [u8; 32],
}

pub struct ShieldedTransfer {
    pub spent: Note,
    pub payment: Note,
    pub change: Note,
}

fn image(key: &[u8; 32], block: &[u8; 64]) -> [u8; 32] {
    *blake3::keyed_hash(key, block).as_bytes()
}

impl Note {
    fn block(&self) -> Zeroizing<[u8; 64]> {
        let mut block = Zeroizing::new([0; 64]);
        block[..32].copy_from_slice(&self.blinding);
        block[32..40].copy_from_slice(&self.value.to_le_bytes());
        block
    }

    pub fn commitment(&self) -> [u8; 32] {
        image(&NOTE, &self.block())
    }

    pub fn nullifier(&self) -> [u8; 32] {
        image(&NF, &self.block())
    }
}

impl ShieldedTransfer {
    fn notes(&self) -> [&Note; 3] {
        [&self.spent, &self.payment, &self.change]
    }
}

impl Drop for ShieldedTransfer {
    fn drop(&mut self) {
        for note in [&mut self.spent, &mut self.payment, &mut self.change] {
            note.blinding.zeroize();
            note.value.zeroize();
        }
    }
}

fn relation(depth: u32) -> TableSpec {
    let mut t = contracts::public_table("blake3_note_split", PUBLIC, 3 * WIDTH + 1 + depth * LEVEL);
    // payment + change = spent. The only carry goes from low to high.
    for limb in 0..2 {
        let mut eq = Port::default();
        for i in 0..3 {
            eq.word(
                NOTES + WIDTH * i + DIGEST + 32 * limb,
                32,
                if i == 0 { -1 } else { 1 },
            );
        }
        eq.add(CARRY, if limb == 0 { -(1i64 << 32) } else { 1 });
        eq.check(&mut t);
    }

    // The spent commitment and nullifier read the very same 320 wires.
    let mut child = 2;
    for i in 0..4 {
        let base = NOTES + if i == 3 { 0 } else { WIDTH * i };
        let words = std::array::from_fn(|j| if j < 10 { base + 32 * j as u32 } else { 0 });
        let key = if i == 3 { &NF } else { &NOTE };
        let out = if depth != 0 && i == 0 {
            child = t.num_wires;
            t.num_wires += DIGEST;
            child
        } else {
            2 + i * DIGEST
        };
        t = blake3_keyed_block(t, key, words, out);
    }

    for level in 0..depth {
        let left = CARRY + 1 + level * LEVEL;
        let right = left + DIGEST;
        let dir = right + DIGEST;
        // child = left + dir * (right - left). The other input is the sibling.
        for j in 0..DIGEST {
            let dl = t.num_wires;
            t.num_wires += 1;
            t.forward_schedule.push(BitSliceOp::And {
                dst: dl,
                a: dir,
                b: left + j,
            });
            t.constraints
                .push(SparseRow::product(vec![(dl, 1)], dir, left + j));
            t.constraints.push(SparseRow::product(
                vec![(child + j, 1), (left + j, -1), (dl, 1)],
                dir,
                right + j,
            ));
        }
        child = if level + 1 == depth {
            2
        } else {
            let out = t.num_wires;
            t.num_wires += DIGEST;
            out
        };
        let words = std::array::from_fn(|j| left + 32 * j as u32);
        t = blake3_keyed_block(t, &NODE, words, child);
    }
    t
}

/// Public row order is spent, payment, change, nullifier (32 bytes each).
pub fn shielded_transfers(rows: Vec<ShieldedTransfer>) -> Result<Witness> {
    shielded_transfers_with_paths(rows.into_iter().map(|row| (row, [])).collect())
}

/// Replace the first public digest with the tree root. Paths run from
/// leaf to root as (sibling, child_is_right). Depth zero exposes the leaf.
/// Check the returned root against an independently trusted ledger root.
pub fn shielded_transfers_with_paths<const D: usize>(
    rows: Vec<(ShieldedTransfer, [([u8; 32], bool); D])>,
) -> Result<Witness> {
    if !(1..=65536).contains(&rows.len()) || D > 8 {
        return Err("expected 1..=65536 shielded transfers and depth 0..=8".into());
    }
    let mut public = vec![0; rows.len() * 128];
    let width = (3 * WIDTH + 1 + D as u32 * LEVEL) as usize;
    let words = width.div_ceil(64);
    let mut openings = Zeroizing::new(vec![0; rows.len() * words]);
    rows.par_iter()
        .zip_eq(openings.par_chunks_exact_mut(words))
        .zip_eq(public.par_chunks_exact_mut(128))
        .with_min_len(32)
        .try_for_each(|(((transfer, path), data), out)| -> Result<()> {
            let total = transfer.payment.value.checked_add(transfer.change.value);
            if total != Some(transfer.spent.value) {
                return Err("expected a balanced u64 note split".into());
            }
            let spent = transfer.spent.block();
            let mut anchor = image(&NOTE, &spent);
            let mut r = Row { data, pos: 0 };
            for note in transfer.notes() {
                r.bytes(&note.blinding);
                r.put(note.value, 64);
            }
            r.put(u64::from((transfer.spent.value as u32) < transfer.payment.value as u32), 1);
            for &(sibling, right) in path {
                let mut pair = Zeroizing::new([anchor, sibling]);
                let mask = 0u8.wrapping_sub(u8::from(right));
                for i in 0..32 {
                    let diff = (anchor[i] ^ sibling[i]) & mask;
                    pair[0][i] ^= diff;
                    pair[1][i] ^= diff;
                }
                r.bytes(pair.as_flattened());
                r.put(u64::from(right), 1);
                anchor = image(&NODE, pair.as_flattened().try_into().unwrap());
            }
            assert_eq!(r.pos, width);
            out[..32].copy_from_slice(&anchor);
            out[32..64].copy_from_slice(&transfer.payment.commitment());
            out[64..96].copy_from_slice(&transfer.change.commitment());
            out[96..].copy_from_slice(&image(&NF, &spent));
            Ok(())
        })?;
    let mut seen = std::collections::HashSet::with_capacity(rows.len());
    if public.chunks_exact(128).any(|row| !seen.insert(&row[96..])) {
        return Err("repeated spent-note nullifier".into());
    }
    let mut w = Witness::new("shielded-transfer", &[]);
    w.prepacked_table(relation(D as u32), rows.len(), public, openings);
    Ok(w)
}

pub(super) fn fixture(n: usize) -> Result<Witness> {
    let mut rows = Vec::with_capacity(n);
    let note = |value| -> Result<Note> {
        let mut blinding = [0; 32];
        getrandom::fill(&mut blinding).map_err(|_| "note entropy")?;
        Ok(Note { value, blinding })
    };
    for _ in 0..n {
        let mut coins = [0; 8];
        getrandom::fill(&mut coins).map_err(|_| "amount entropy")?;
        let value = u64::from_le_bytes(coins) | (1 << 63);
        getrandom::fill(&mut coins).map_err(|_| "amount entropy")?;
        let amount = u64::from_le_bytes(coins) >> 1;
        rows.push(ShieldedTransfer {
            spent: note(value)?,
            payment: note(amount)?,
            change: note(value - amount)?,
        });
    }
    shielded_transfers(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(spent: u64, payment: u64, change: u64) -> ShieldedTransfer {
        let note = |value, id| Note {
            value,
            blinding: [id; 32],
        };
        ShieldedTransfer {
            spent: note(spent, 1),
            payment: note(payment, 2),
            change: note(change, 3),
        }
    }

    #[test]
    fn full_width_conservation_and_images() -> Result<()> {
        for bad in [
            split(0, u64::MAX, 1),
            split(1, u64::MAX, 2),
            split(200, 199, 0),
        ] {
            assert!(shielded_transfers(vec![bad]).is_err());
        }
        assert!(shielded_transfers(vec![split(10, 5, 5), split(10, 6, 4)]).is_err());
        let w = shielded_transfers(vec![
            split(0, 0, 0),
            split(1 << 32, u32::MAX as u64, 1),
            split(u64::MAX, u64::MAX - 1, 1),
        ])?;
        let spec = &w.srel.tables[0];
        assert_eq!(spec.public_ties, PUBLIC);
        assert!(spec.check_schedule());
        for i in 0..3 {
            let mut row = crate::tests::check_row(&w, 0, i);
            for bit in [2, 257, 513, 769, 1025, NOTES, NOTES + 319, CARRY] {
                row[bit as usize] ^= true;
                assert!(!spec.check_assignment(&row), "wire {bit}");
                row[bit as usize] ^= true;
            }
        }
        // Recompute all hash gates and all public images for a wrapping
        // split. The high limb must still reject the complete assignment.
        let bad = split(0, u64::MAX, 1);
        let public = [
            bad.spent.commitment(),
            bad.payment.commitment(),
            bad.change.commitment(),
            bad.spent.nullifier(),
        ];
        let bits = |bytes: &[u8]| {
            bytes
                .iter()
                .flat_map(|&b| (0..8).map(move |j| b >> j & 1 == 1))
                .collect::<Vec<_>>()
        };
        let mut hints = vec![];
        for note in bad.notes() {
            hints.extend(bits(&note.block()[..40]));
        }
        hints.push(true);
        let inputs = bits(public.as_flattened());
        assert!(!spec.check_forward_satisfies_matrix(&inputs, &hints));
        let mut without_high = spec.clone();
        without_high.constraints.remove(1);
        assert!(without_high.check_forward_satisfies_matrix(&inputs, &hints));
        Ok(())
    }

    #[test]
    fn nullifier_binds_only_the_complete_spent_opening() -> Result<()> {
        let mut second = split(10, 5, 5);
        second.payment.blinding[31] ^= 1;
        let w = shielded_transfers(vec![split(10, 5, 5)])?;
        let next = shielded_transfers(vec![second])?;
        assert_eq!(w.srel, next.srel);
        assert_eq!(w.statement[..32], next.statement[..32]);
        assert_ne!(w.statement[32..64], next.statement[32..64]);
        assert_eq!(w.statement[64..], next.statement[64..]);
        let mut note = split(10, 5, 5).spent;
        let nf = note.nullifier();
        assert_ne!(nf, note.commitment());
        note.value ^= 1 << 63;
        assert_ne!(nf, note.nullifier());
        note.value ^= 1 << 63;
        note.blinding[31] ^= 1;
        assert_ne!(nf, note.nullifier());
        Ok(())
    }

    #[test]
    fn co_spliff_trace_matches_every_wire() -> Result<()> {
        use crate::co_spliff::{share_hints, trace_rep3};
        let w = shielded_transfers(vec![split(1 << 32, 1, u32::MAX as u64)])?;
        let (shares, traffic) = trace_rep3(&w.srel.tables[0], &w.statement, share_hints(&w)?)?;
        assert!(traffic.gates.rounds > 0);
        let row = crate::tests::check_row(&w, 0, 0);
        for (i, bit) in row.into_iter().enumerate() {
            let byte = shares.iter().fold(0, |x, pair| x ^ pair[0][i / 8]);
            assert_eq!((byte >> (i % 8)) & 1, bit as u8, "wire {i}");
        }
        Ok(())
    }

    #[test]
    fn path_hides_leaf_and_binds_order() -> Result<()> {
        let path = std::array::from_fn::<_, 8, _>(|i| ([i as u8; 32], i % 2 != 0));
        let x = split(4096, 1, 4095);
        let leaf = x.spent.commitment();
        let nf = x.spent.nullifier();
        let w = shielded_transfers_with_paths(vec![(x, path)])?;
        let spec = &w.srel.tables[0];
        assert!(spec.num_wires < 200_000);
        assert!(spec.check_schedule());
        assert_ne!(w.statement[..32], leaf);
        assert_eq!(w.statement[96..128], nf);
        let mut row = crate::tests::check_row(&w, 0, 0);
        for i in 0..path.len() as u32 {
            let bit = (CARRY + (i + 1) * LEVEL) as usize;
            row[bit] ^= true;
            assert!(!spec.check_assignment(&row));
            row[bit] ^= true;
        }
        Ok(())
    }
}
