//! One spent note, a payment and change. Public images are short binary
//! lattice commitments C = A [r || bits(value)] mod 2^32 and a deterministic
//! nullifier N = B r_in mod 2^32. A and B have separate public XOF domains.
//! Deliberately small demonstration parameters (64-bit images). A ledger
//! must check membership and reject reused nullifiers. No production
//! security level, owner authentication or anonymity set is claimed.
use super::*;

const VALUE: u32 = 12;
const BLIND: u32 = 96;
const WIDTH: u32 = BLIND + VALUE;
const PUBLIC: u32 = 4 * 64;
const NOTES: u32 = 2 + PUBLIC;
const QUOT: u32 = NOTES + 3 * WIDTH;
const CARRY_BITS: u32 = 7; // each dot product is strictly below 108 * 2^32

#[derive(Clone, Copy)]
pub struct Note {
    pub value: u16,
    pub blinding: [u8; 12],
}

pub struct ShieldedTransfer {
    pub spent: Note,
    pub payment: Note,
    pub change: Note,
}

impl ShieldedTransfer {
    fn notes(&self) -> [Note; 3] {
        [self.spent, self.payment, self.change]
    }
}

fn matrix(domain: &str, width: u32) -> [Vec<u32>; 2] {
    let mut stream = blake3::Hasher::new_derive_key(domain).finalize_xof();
    std::array::from_fn(|_| {
        (0..width)
            .map(|_| {
                let mut bytes = [0; 4];
                stream.fill(&mut bytes);
                u32::from_le_bytes(bytes)
            })
            .collect()
    })
}

fn product(row: &[u32], note: Note) -> u64 {
    let bits = note
        .blinding
        .into_iter()
        .chain(note.value.to_le_bytes())
        .flat_map(|byte| (0..8).map(move |j| (byte >> j) & 1));
    row.iter()
        .zip(bits)
        .map(|(&a, b)| u64::from(a) * u64::from(b))
        .sum()
}

/// The public row contains C_spent, C_payment, C_change and N_spent.
/// Only the image equations use modular quotients. The independent value
/// equation is an equality in Z, including at the 12-bit range boundary.
pub fn shielded_transfers(rows: Vec<ShieldedTransfer>) -> Result<Witness> {
    if !(1..=65536).contains(&rows.len()) {
        return Err("expected 1..=65536 shielded transfers".into());
    }
    let a = matrix("spliff/note/commitment/v1", WIDTH);
    let b = matrix("spliff/note/nullifier/v1", BLIND);
    let mut spec = contracts::public_table(
        "note_openings_and_balance",
        PUBLIC,
        3 * WIDTH + 8 * CARRY_BITS,
    );
    let mut balance = Port::default();
    for i in 0..3 {
        balance.word(
            NOTES + i * WIDTH + BLIND,
            VALUE,
            if i == 0 { 1 } else { -1 },
        );
    }
    balance.check(&mut spec);
    for i in 0..8u32 {
        let note = if i < 6 { i / 2 } else { 0 };
        let row = &(if i < 6 { &a } else { &b })[i as usize % 2];
        let mut eq = Port::default();
        for (j, &coefficient) in row.iter().enumerate() {
            eq.add(NOTES + note * WIDTH + j as u32, coefficient);
        }
        eq.word(2 + i * 32, 32, -1);
        eq.word(QUOT + i * CARRY_BITS, CARRY_BITS, -(1i64 << 32));
        eq.check(&mut spec);
    }

    let mut public = Vec::with_capacity(rows.len() * 32);
    let mut quotients = Vec::with_capacity(rows.len());
    let mut seen = std::collections::HashSet::new();
    for transfer in &rows {
        let notes = transfer.notes();
        if notes.iter().any(|n| n.value >= 1 << VALUE)
            || transfer.payment.value + transfer.change.value != transfer.spent.value
        {
            return Err("expected a balanced 12-bit note split".into());
        }
        let products: [u64; 8] = std::array::from_fn(|i| {
            if i < 6 {
                product(&a[i % 2], notes[i / 2])
            } else {
                product(&b[i % 2], transfer.spent)
            }
        });
        if !seen.insert([products[6] as u32, products[7] as u32]) {
            return Err("repeated spent-note nullifier".into());
        }
        for value in products {
            public.extend_from_slice(&(value as u32).to_le_bytes());
        }
        quotients.push(products.map(|v| v >> 32));
    }
    let mut w = Witness::new("shielded-transfer", &[]);
    w.output_table(spec, rows.len(), Some(public), 1, move |i, r| {
        for note in rows[i].notes() {
            r.bytes(&note.blinding);
            r.put(note.value.into(), VALUE as usize);
        }
        for q in quotients[i] {
            r.put(q, CARRY_BITS as usize);
        }
    });
    Ok(w)
}

pub(super) fn fixture(n: usize) -> Result<Witness> {
    let mut rows = Vec::with_capacity(n);
    let note = |value| -> Result<Note> {
        let mut blinding = [0; 12];
        getrandom::fill(&mut blinding).map_err(|_| "note entropy")?;
        Ok(Note { value, blinding })
    };
    for _ in 0..n {
        let mut coins = [0; 2];
        getrandom::fill(&mut coins).map_err(|_| "amount entropy")?;
        let value = 2048 + (u16::from_le_bytes(coins) & 2047);
        getrandom::fill(&mut coins).map_err(|_| "amount entropy")?;
        let amount = 1 + (u16::from_le_bytes(coins) & 1023);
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

    fn split(spent: u16, payment: u16, change: u16) -> ShieldedTransfer {
        let note = |value, id| Note {
            value,
            blinding: [id; 12],
        };
        ShieldedTransfer {
            spent: note(spent, 1),
            payment: note(payment, 2),
            change: note(change, 3),
        }
    }

    #[test]
    fn only_balanced_distinct_spends() -> Result<()> {
        for bad in [split(1, 4095, 2), split(4096, 4095, 1), split(200, 199, 0)] {
            assert!(shielded_transfers(vec![bad]).is_err());
        }
        assert!(shielded_transfers(vec![split(10, 5, 5), split(10, 6, 4)]).is_err());
        let w = shielded_transfers(vec![split(4095, 2048, 2047)])?;
        let spec = &w.srel.tables[0];
        assert!(spec.constraints.iter().all(|r| r.is_linear()));
        let mut row = crate::tests::check_row(&w, 0, 0);
        for bit in 2..row.len() {
            row[bit] ^= true;
            assert!(!spec.check_assignment(&row), "wire {bit}");
            row[bit] ^= true;
        }
        // New openings for the outputs should leave the spent note and
        // its nullifier intact. No balance or blinding enters the trailer.
        let mut rerandomized = split(4095, 2048, 2047);
        rerandomized.payment.blinding = [4; 12];
        let next = shielded_transfers(vec![rerandomized])?;
        assert_eq!(w.srel, next.srel);
        assert_eq!(w.statement[..8], next.statement[..8]);
        assert_ne!(w.statement[8..16], next.statement[8..16]);
        assert_eq!(w.statement[16..], next.statement[16..]);
        Ok(())
    }
}
