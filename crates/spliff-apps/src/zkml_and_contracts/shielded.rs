//! Bearer notes. The secret blinding authorizes spending. Use independent
//! uniformly random openings and deliver them privately. The ledger must
//! authenticate the spent commitment (or anchor) and track nullifiers.
//! The public BLAKE3 keys separate commitments, nullifiers and tree nodes.
use super::*;
use crate::hashes::blake3_keyed_block;
use rayon::prelude::*;
use spliff_core::srel::WireLink;
use std::sync::LazyLock;

static NOTE: LazyLock<[u8; 32]> =
    LazyLock::new(|| blake3::derive_key("spliff/note/commitment/v2", &[]));
static NF: LazyLock<[u8; 32]> =
    LazyLock::new(|| blake3::derive_key("spliff/note/nullifier/v2", &[]));
static NODE: LazyLock<[u8; 32]> =
    LazyLock::new(|| blake3::derive_key("spliff/note/parent/v2", &[]));
const DIGEST: u32 = 256;
const WIDTH: u32 = DIGEST + 64;
const LIMB: u32 = 56;
const MASKED: u32 = DIGEST + DIGEST.div_ceil(LIMB);
const LEVEL: u32 = 2 * (DIGEST + MASKED + 1);
type Path<const D: usize> = [([u8; 32], bool); D];

#[derive(Clone, Copy, Zeroize)]
pub struct Note {
    pub value: u64,
    pub blinding: [u8; 32],
}

#[derive(Zeroize)]
#[zeroize(drop)]
pub struct ShieldedTransfer {
    pub spent: Note,
    pub payment: Note,
    pub change: Note,
}

/// Spend two independently authenticated notes with a public fee.
#[derive(Zeroize)]
#[zeroize(drop)]
pub struct ShieldedJoin {
    pub inputs: [Note; 2],
    pub outputs: [Note; 2],
    pub fee: u64,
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

fn relation(inputs: u32, depth: u32, links: &mut Vec<WireLink>) -> TableSpec {
    let join = inputs == 2;
    let fee = 2 + (2 * inputs + 2) * DIGEST;
    let notes = fee + if join { 64 } else { 0 };
    let carry = notes + (inputs + 2) * WIDTH;
    let paths = carry + if join { 14 } else { 1 };
    let mut t = contracts::public_table(
        if join {
            "blake3_note_join"
        } else {
            "blake3_note_split"
        },
        notes - 2,
        paths - notes + inputs * depth * LEVEL,
    );

    // With two inputs and three debits the carry lies in [-2,1].
    // A split needs just one nonnegative carry across the 32-bit boundary.
    // No outgoing carry is allowed on the final limb in either case.
    let bits = if join { 8 } else { 32 };
    for i in 0..64 / bits {
        let mut eq = Port::default();
        for j in 0..inputs + 2 {
            eq.word(
                notes + WIDTH * j + DIGEST + bits * i,
                bits,
                if j < inputs { -1 } else { 1 },
            );
        }
        if join {
            eq.word(fee + bits * i, bits, 1);
            if i > 0 {
                eq.add(carry + 2 * i - 2, -1);
                eq.add(carry + 2 * i - 1, 2);
            }
            if i < 7 {
                eq.add(carry + 2 * i, 256);
                eq.add(carry + 2 * i + 1, -512);
            }
        } else {
            eq.add(carry, if i == 0 { -(1i64 << 32) } else { 1 });
        }
        eq.check(&mut t);
    }

    let public = |i: u32| std::array::from_fn(|j| [2 + i * DIGEST + j as u32, 0]);
    let mut blocks = Vec::new();
    for i in 0..inputs + 2 {
        let base = notes + i * WIDTH;
        let mut words = std::array::from_fn(|j| if j < 10 { base + 32 * j as u32 } else { 0 });
        if i < inputs {
            blocks.push((*NF, words, public(inputs + 2 + i)));
        }
        let mut key = *NOTE;
        if i < inputs {
            for level in 0..depth {
                let left = paths + (i * depth + level) * LEVEL;
                let right = left + DIGEST;
                let masked = right + DIGEST;
                let dir = left + LEVEL - 2;
                linear(&mut t, [(dir, 1), (dir + 1, 1), (1, -1)]);
                // Exactly one product bank is active. Each limb has one
                // extra output bit, forced to zero by its unsigned product.
                for side in 0..2 {
                    for j in (0..DIGEST).step_by(LIMB as usize) {
                        links.push(WireLink::Product {
                            table: 0,
                            a: dir + side,
                            a_bits: 1,
                            b: left + side * DIGEST + j,
                            b_bits: (DIGEST - j).min(LIMB) as u8,
                            out: masked + side * MASKED + j + j / LIMB,
                        });
                    }
                }
                let child = std::array::from_fn(|j| {
                    let bit = masked + j as u32 + j as u32 / LIMB;
                    [bit, bit + MASKED]
                });
                blocks.push((key, words, child));
                key = *NODE;
                words = std::array::from_fn(|j| left + 32 * j as u32);
            }
        }
        blocks.push((key, words, public(i)));
    }
    let mut t = blake3_keyed_block(t, blocks);
    if join {
        // Hash outputs are tied to the two public nullifiers. Each
        // half-adder's low bit is their XOR. Majority(a,b,1) is OR.
        let nf = fee - 2 * DIGEST;
        let mut differences = [0; DIGEST as usize];
        for (i, dst) in differences.iter_mut().enumerate() {
            let a = nf + i as u32;
            *dst = t.num_wires;
            t.num_wires += 2;
            Builder::new(&mut t).count3([a, a + DIGEST, 0], Some(*dst), *dst + 1);
        }
        let mut live = differences.len();
        while live > 1 {
            for j in 0..live / 2 {
                let dst = t.num_wires;
                t.num_wires += 1;
                let pair = [differences[2 * j], differences[2 * j + 1], 1];
                Builder::new(&mut t).count3(pair, None, dst);
                differences[j] = dst;
            }
            live /= 2;
        }
        linear(&mut t, [(differences[0], 1), (1, -1)]);
    }
    t
}

/// Public row order is spent, payment, change, nullifier (32 bytes each).
pub fn shielded_transfers(rows: Vec<ShieldedTransfer>) -> Result<Witness> {
    batch::<1, 0, _>(&rows, |r| ([&r.spent], [&r.payment, &r.change], 0, [&[]]))
}

/// Replace the first public digest with the tree root. Paths run from
/// leaf to root as (sibling, child_is_right). Depth zero exposes the leaf.
/// Check the returned root against an independently trusted ledger root.
pub fn shielded_transfers_with_paths<const D: usize>(
    rows: Vec<(ShieldedTransfer, Path<D>)>,
) -> Result<Witness> {
    batch(&rows, |(r, p)| {
        ([&r.spent], [&r.payment, &r.change], 0, [p])
    })
}

/// Verifier inputs in public wire order. At depth zero, anchors are
/// commitments. Otherwise they are Merkle roots, one per input.
pub struct ShieldedJoinPublic {
    pub anchors: [[u8; 32]; 2],
    pub outputs: [[u8; 32]; 2],
    pub nullifiers: [[u8; 32]; 2],
    pub fee: u64,
}

/// Rebuild a join statement without openings or authentication paths.
/// The ledger must authenticate the anchors and check prior spends.
pub fn shielded_join_relation(
    depth: usize,
    rows: &[ShieldedJoinPublic],
) -> Result<(SrelBundle, Vec<u8>)> {
    if !(1..=65536).contains(&rows.len()) || depth > 8 {
        return Err("invalid shielded join layout".into());
    }
    let mut seen = std::collections::HashSet::with_capacity(2 * rows.len());
    let mut public = Vec::with_capacity(200 * rows.len());
    for row in rows {
        for digest in &row.nullifiers {
            if !seen.insert(digest) {
                return Err("repeated spent-note nullifier".into());
            }
        }
        public.extend_from_slice(row.anchors.as_flattened());
        public.extend_from_slice(row.outputs.as_flattened());
        public.extend_from_slice(row.nullifiers.as_flattened());
        public.extend_from_slice(&row.fee.to_le_bytes());
    }
    let (mut w, spec) = setup(2, depth);
    w.output_table(spec, rows.len(), Some(public), 1, |_, _| unreachable!());
    Ok((w.srel, w.statement))
}

/// Public rows contain the two spent commitments, two output commitments,
/// two nullifiers, and the little-endian u64 fee, in that order.
pub fn shielded_joins(rows: Vec<ShieldedJoin>) -> Result<Witness> {
    batch::<2, 0, _>(&rows, |r| {
        (r.inputs.each_ref(), r.outputs.each_ref(), r.fee, [&[], &[]])
    })
}

/// Each input has its own leaf-to-root path. Authenticate both public
/// anchors and reject duplicate or previously spent public nullifiers.
pub fn shielded_joins_with_paths<const D: usize>(
    rows: Vec<(ShieldedJoin, [Path<D>; 2])>,
) -> Result<Witness> {
    batch(&rows, |(r, p)| {
        (
            r.inputs.each_ref(),
            r.outputs.each_ref(),
            r.fee,
            p.each_ref(),
        )
    })
}

fn batch<const I: usize, const D: usize, T: Sync>(
    rows: &[T],
    parts: impl Fn(&T) -> ([&Note; I], [&Note; 2], u64, [&Path<D>; I]) + Sync,
) -> Result<Witness> {
    if !(1..=65536).contains(&rows.len()) || D > 8 {
        return Err("expected 1..=65536 shielded transfers and depth 0..=8".into());
    }
    let (mut w, spec) = setup(I, D);
    let stride = spec.public_ties as usize / 8;
    let width = spec.num_hints as usize;
    let words = width.div_ceil(64);
    let mut public = vec![0; rows.len() * stride];
    let mut openings = Zeroizing::new(vec![0; rows.len() * words]);
    let nf = 32 * (I + 2);
    rows.par_iter()
        .zip_eq(openings.par_chunks_exact_mut(words))
        .zip_eq(public.par_chunks_exact_mut(stride))
        .with_min_len(32)
        .try_for_each(|((transfer, data), out)| -> Result<()> {
            let (inputs, outputs, fee, paths) = parts(transfer);
            let total = |notes: &[&Note]| notes.iter().map(|n| u128::from(n.value)).sum::<u128>();
            if total(&inputs) != total(&outputs) + u128::from(fee) {
                return Err("unbalanced note transfer".into());
            }
            let mut r = Row { data, pos: 0 };
            for note in inputs.into_iter().chain(outputs) {
                r.bytes(&note.blinding);
                r.put(note.value, 64);
            }
            if I == 2 {
                out[nf + 64..].copy_from_slice(&fee.to_le_bytes());
                let mut carry = 0;
                for i in 0..7 {
                    let byte = |v: u64| (v >> (8 * i)) as u8 as i32;
                    carry += byte(inputs[0].value) + byte(inputs[1].value)
                        - byte(outputs[0].value)
                        - byte(outputs[1].value)
                        - byte(fee);
                    carry >>= 8;
                    r.put((carry & 3) as u64, 2);
                }
            } else {
                r.put(
                    u64::from((inputs[0].value as u32) < outputs[0].value as u32),
                    1,
                );
            }
            for (i, note) in inputs.into_iter().enumerate() {
                let spent = note.block();
                out[nf + i * 32..][..32].copy_from_slice(&image(&NF, &spent));
                let mut anchor = image(&NOTE, &spent);
                for &(sibling, right) in paths[i] {
                    let mut pair = Zeroizing::new([anchor, sibling]);
                    let mask = 0u8.wrapping_sub(u8::from(right));
                    for j in 0..32 {
                        let diff = (anchor[j] ^ sibling[j]) & mask;
                        pair[0][j] ^= diff;
                        pair[1][j] ^= diff;
                    }
                    r.bytes(pair.as_flattened());
                    for active in [!right, right] {
                        let mask = 0u64.wrapping_sub(u64::from(active));
                        for limb in anchor.chunks(LIMB as usize / 8) {
                            let mut bytes = [0; 8];
                            bytes[..limb.len()].copy_from_slice(limb);
                            r.put(u64::from_le_bytes(bytes) & mask, 8 * limb.len() + 1);
                        }
                    }
                    r.put(1 << u8::from(right), 2);
                    anchor = image(&NODE, pair.as_flattened().try_into().unwrap());
                }
                out[i * 32..][..32].copy_from_slice(&anchor);
            }
            for (dst, note) in out[I * 32..nf].chunks_exact_mut(32).zip(outputs) {
                dst.copy_from_slice(&note.commitment());
            }
            assert_eq!(r.pos, width);
            Ok(())
        })?;
    let mut seen = std::collections::HashSet::with_capacity(I * rows.len());
    for row in public.chunks_exact(stride) {
        for digest in row[nf..nf + 32 * I].chunks_exact(32) {
            if !seen.insert(digest) {
                return Err("repeated spent-note nullifier".into());
            }
        }
    }
    w.prepacked_table(spec, rows.len(), public, openings);
    Ok(w)
}

fn setup(inputs: usize, depth: usize) -> (Witness, TableSpec) {
    let mut links = vec![];
    let spec = relation(inputs as u32, depth as u32, &mut links);
    let mut w = Witness::new(
        if inputs == 1 {
            "shielded-transfer"
        } else {
            "shielded-join"
        },
        &[],
    );
    if !links.is_empty() {
        w.srel.hotwire = Some(HotwireLinkSpec {
            regions: vec![],
            virtual_reads: vec![],
            bindings: links,
        });
    }
    (w, spec)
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

    const PUBLIC: u32 = 4 * DIGEST;
    const NOTES: u32 = 2 + PUBLIC;
    const CARRY: u32 = NOTES + 3 * WIDTH;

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
    fn join_rejects_same_note_twice() -> Result<()> {
        let note = |value, id| Note { value, blinding: [id; 32] };
        let [a, b] = [note(100, 1), note(100, 2)];
        let outputs = [note(200, 3), note(0, 4)];
        let join = |second| ShieldedJoin { inputs: [a, second], outputs, fee: 0 };
        assert!(shielded_joins(vec![join(a)]).is_err());

        // Both leaves use the same trusted anchor. Replace the entire
        // second opening, including its path, with the first one.
        let leaves = [a.commitment(), b.commitment()];
        let root = image(&NODE, leaves.as_flattened().try_into().unwrap());
        let paths = [[(leaves[1], false)], [(leaves[0], true)]];
        let w = shielded_joins_with_paths(vec![(join(b), paths)])?;
        let public = ShieldedJoinPublic {
            anchors: [root; 2],
            outputs: outputs.map(|n| n.commitment()),
            nullifiers: [a.nullifier(), b.nullifier()],
            fee: 0,
        };
        let (key, statement) = shielded_join_relation(1, &[public])?;
        assert!(key == w.srel);
        assert_eq!(statement, w.statement);
        let mut duplicate = statement.clone();
        duplicate.copy_within(128..160, 160);
        let t = &key.tables[0];
        let mut words = vec![0; t.public_ties.div_ceil(32) as usize];
        let mut h = vec![0; t.num_hints as usize];
        w.streams[0].fill_batch(0, 1, &mut words, &mut h);
        let mut hints: Vec<_> = h.iter().map(|&v| v != 0).collect();
        let width = WIDTH as usize;
        hints.copy_within(0..width, width);
        let path = 4 * width + 14;
        hints.copy_within(path..path + LEVEL as usize, path + LEVEL as usize);
        let bits: Vec<_> = (0..t.public_ties as usize)
            .map(|i| duplicate[i / 8] >> (i % 8) & 1 != 0)
            .collect();
        assert!(!t.check_forward_satisfies_matrix(&bits, &hints));
        let mut control = t.clone();
        control.constraints.pop(); // only the final nonzero equation
        assert!(control.check_forward_satisfies_matrix(&bits, &hints));
        assert!(crate::reprove::claim(&key, &statement, &statement, &w.streams()));
        assert!(!crate::reprove::claim(&key, &statement, &duplicate, &w.streams()));
        Ok(())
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
        for note in [bad.spent, bad.payment, bad.change] {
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
