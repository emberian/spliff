//! Stream SOLCAP data shreds, signer bitmap and SBNK changes in process.
//! The certificate in a slot's own footer targets an earlier slot.
use super::*;
use hashes::{sha_chain, Block, Hash, IV};
mod journal;
use spliff_core::TwistMemSpec;
use std::{fs, path::Path};

pub mod sbpf_vm;

const REGISTRY: &[u8; 644 * 121] = include_bytes!("../../../apps/solana-slot/epoch-1117.bin");
type Digest = [u8; 32];
fn take<'a>(p: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (x, rest) = p.split_at_checked(n).ok_or("short SOLCAP record")?;
    *p = rest;
    Ok(x)
}
fn get<const N: usize>(p: &mut &[u8]) -> Result<[u8; N]> {
    Ok(take(p, N)?.try_into()?)
}
fn num(p: &mut &[u8]) -> Result<u64> {
    Ok(u64::from_le_bytes(get(p)?))
}
fn short(p: &mut &[u8]) -> Result<usize> {
    Ok(u16::from_le_bytes(get(p)?) as usize)
}

mod crypto;

struct Leader {
    signature: [u8; 64],
    root: Digest,
    sha_rows: [usize; 32],
    first_size: u16,
}

struct Ledger {
    footer: Vec<u8>,
    block_id: Digest,
    signatures: Vec<Leader>,
}
fn ledger(root: &Path, slot: u64, rows: &mut Vec<Block>) -> Result<Ledger> {
    let raw = fs::read(root.join(format!("blocks/shreds-{slot}.bin")))?;
    if raw.is_empty() || raw.len() % (32 * 1205) != 0 {
        return Err("partial FEC set".into());
    }
    let mut parts = vec![];
    let mut part = vec![];
    let mut signatures = vec![];
    let mut roots = Vec::new();
    for (k, set) in raw.chunks_exact(32 * 1205).enumerate() {
        let mut fec = None;
        let mut sha_rows = [0; 32];
        for (j, p) in set.chunks_exact(1205).enumerate() {
            let s = &p[2..];
            if p[..2] != 1203u16.to_le_bytes()
                || s[..64] != set[2..66]
                || s[64] != 0x96
                || s[65..73] != slot.to_le_bytes()
                || s[73..77] != ((32 * k + j) as u32).to_le_bytes()
                || s[77..79] != 50093u16.to_le_bytes()
                || s[79..83] != ((32 * k) as u32).to_le_bytes()
                || s[83..85] != 1u16.to_le_bytes()
            {
                return Err("unexpected data shred".into());
            }
            let end = u16::from_le_bytes(s[86..88].try_into()?) as usize;
            part.extend_from_slice(s.get(88..end).filter(|_| end <= 1051).ok_or("shred size")?);
            if s[85] & 64 != 0 {
                parts.push(std::mem::take(&mut part));
            }
            let mut d = sha_chain(rows, IV, 0, &[b"\0SOLANA_MERKLE_SHREDS_LEAF", &s[64..1083]]);
            for (i, sib) in s[1083..].chunks_exact(20).enumerate() {
                let (l, r) = if j >> i & 1 != 0 {
                    (sib, &d[..20])
                } else {
                    (&d[..20], sib)
                };
                d = sha_chain(rows, IV, 0, &[b"\x01SOLANA_MERKLE_SHREDS_NODE", l, r]);
            }
            sha_rows[j] = rows.len() - 1;
            if fec.replace(d).is_some_and(|old| old != d)
                || (k != 0 && s[1051..1083] != roots[k - 1])
            {
                return Err("inconsistent FEC chain".into());
            }
        }
        let d = fec.ok_or("empty FEC set")?;
        signatures.push(Leader {
            signature: set[2..66].try_into()?,
            root: d,
            sha_rows,
            first_size: u16::from_le_bytes(set[88..90].try_into()?),
        });
        roots.push(d);
    }
    if !part.is_empty() || parts.len() < 3 || signatures.len() < 3 {
        return Err("incomplete ledger".into());
    }
    // The relation wires both markers to packet zero of their FEC set.
    for (part, fec) in [
        (&parts[0], 0),
        (&parts[parts.len() - 2], signatures.len() - 2),
    ] {
        let packet = &raw[32 * 1205 * fec + 2..];
        let end = u16::from_le_bytes(packet[86..88].try_into()?) as usize;
        if &packet[88..end] != part.as_slice() {
            return Err("unsupported marker layout".into());
        }
    }
    let header = parts[0].get(14..54).ok_or("short ledger header")?;
    roots.push(sha_chain(
        rows,
        IV,
        0,
        &[header, &(roots.len() as u32).to_le_bytes()],
    ));
    while roots.len() > 1 {
        roots = roots
            .chunks(2)
            .map(|pair| {
                sha_chain(
                    rows,
                    IV,
                    0,
                    &[
                        b"\x01SOLANA_MERKLE_SHREDS_NODE",
                        &pair[0][..20],
                        &pair[pair.len() - 1][..20],
                    ],
                )
            })
            .collect();
    }
    let mut f = parts[parts.len() - 2]
        .get(11..)
        .ok_or("short ledger footer")?;
    if short(&mut f)? != f.len() || f.len() < 41 || f.first() != Some(&1) {
        return Err("invalid ledger footer".into());
    }
    Ok(Ledger {
        footer: f.to_vec(),
        block_id: roots[0],
        signatures,
    })
}

struct Cert {
    agent: u8,
    bits: usize,
    target: u64,
    id: Digest,
    sig: [u8; 96],
    selected: [bool; 644],
}
fn cert(footer: &[u8]) -> Result<Cert> {
    let mut f = footer.get(41..).ok_or("missing certificate")?;
    let agent = get::<1>(&mut f)?[0];
    take(&mut f, agent as usize)?;
    if get::<1>(&mut f)? != [1] {
        return Err("no FastFinal certificate".into());
    }
    let target = num(&mut f)?;
    let id = get(&mut f)?;
    let sig = get(&mut f)?;
    let len = short(&mut f)?;
    let mut map = take(&mut f, len)?;
    if get::<1>(&mut f)? != [0] || get::<1>(&mut map)? != [0] {
        return Err("expected base-2 bitmap".into());
    }
    let bits = short(&mut map)?;
    if !(1..=644).contains(&bits)
        || map.len() != bits.div_ceil(8)
        || map[map.len() - 1] >> ((bits - 1) % 8) != 1
    {
        return Err("malformed rank bitmap".into());
    }
    let selected = std::array::from_fn(|i| i < bits && map[i / 8] >> (i % 8) & 1 != 0);
    Ok(Cert {
        agent,
        bits,
        target,
        id,
        sig,
        selected,
    })
}

// Record every chunk and parent compression. A root has 32 output blocks
// because LtHash consumes 2048 bytes instead of a single chaining value.
fn xof(input: &[u8], rows: &mut Vec<Block>) -> [u16; 1024] {
    fn node(data: &[u8], counter: u64, rows: &mut Vec<Block>) -> Block {
        if data.len() <= 1024 {
            let mut cv = IV;
            for (i, chunk) in data.chunks(64).enumerate() {
                let mut b = Block::new(cv, chunk, u32::from(i == 0));
                b.counter = counter;
                if (i + 1) * 64 >= data.len() {
                    b.flags |= 2;
                    return b;
                }
                cv = b.blake();
                rows.push(b);
            }
            unreachable!()
        }
        let split = data.len().next_power_of_two() / 2;
        let mut words = [0; 16];
        for (j, (chunk, c)) in [
            (&data[..split], counter),
            (&data[split..], counter + (split / 1024) as u64),
        ]
        .into_iter()
        .enumerate()
        {
            let b = node(chunk, c, rows);
            words[j * 8..j * 8 + 8].copy_from_slice(&b.blake());
            rows.push(b);
        }
        Block {
            cv: IV,
            words,
            len: 64,
            flags: 4,
            counter: 0,
        }
    }
    let mut b = node(input, 0, rows);
    b.flags |= 8;
    let mut out = [0; 1024];
    for (i, chunk) in out.chunks_exact_mut(32).enumerate() {
        b.counter = i as u64;
        for (w, p) in b.blake16().into_iter().zip(chunk.chunks_exact_mut(2)) {
            p[0] = w as u16;
            p[1] = (w >> 16) as u16;
        }
        rows.push(b);
    }
    out
}

fn side(
    p: &mut &[u8],
    key: &Digest,
    rows: Option<&mut Vec<Block>>,
    input: &mut Vec<u8>,
) -> Result<[u16; 1024]> {
    match get::<1>(p)?[0] {
        0 => return Ok([0; 1024]),
        1 => (),
        _ => return Err("SBNK tag".into()),
    }
    let lamports = num(p)?;
    let owner = take(p, 32)?;
    let exec = take(p, 1)?;
    if exec[0] > 1 {
        return Err("invalid SBNK executable flag".into());
    }
    let n = usize::try_from(num(p)?)?;
    let data = take(p, n)?;
    if lamports == 0 {
        return Ok([0; 1024]);
    }
    let balance = lamports.to_le_bytes();
    let parts = [balance.as_slice(), data, exec, owner, key];
    if let Some(rows) = rows {
        input.clear();
        input.reserve(n + 73);
        for part in parts {
            input.extend_from_slice(part);
        }
        return Ok(xof(input, rows));
    }
    // The VM emits its own trace for the selected pair. Other callers
    // replaying just a transfer also need only the lattice contribution.
    let mut hash = blake3::Hasher::new();
    for part in parts {
        hash.update(part);
    }
    let mut bytes = [[0; 2]; 1024];
    hash.finalize_xof().fill(bytes.as_flattened_mut());
    Ok(bytes.map(u16::from_le_bytes))
}

fn bank(
    mut p: &[u8],
    slot: u64,
    bank_hash: Digest,
    w: Option<&mut Witness>,
    trace: &mut sbpf_vm::FullTrace,
) -> Result<()> {
    if take(&mut p, 8)? != b"SBNK\x01\0\0\0" || num(&mut p)? != slot {
        return Err("wrong bank journal".into());
    }
    take(&mut p, 16)?;
    let parent = take(&mut p, 32)?;
    let poh = take(&mut p, 32)?;
    if take(&mut p, 32)? != bank_hash {
        return Err("bank/ledger slot mismatch".into());
    }
    let sigs = take(&mut p, 8)?;
    let pre = take(&mut p, 2048)?;
    let post = take(&mut p, 2048)?;
    let n = usize::try_from(num(&mut p)?)?;
    if n == 0 || n > p.len() / 34 {
        return Err("invalid SBNK record count".into());
    }
    let mut state: [u16; 1024] =
        std::array::from_fn(|i| u16::from_le_bytes([pre[2 * i], pre[2 * i + 1]]));
    trace.start(parent, poh, sigs, state)?;
    let mut changes = w.as_ref().map(|w| journal::Journal::new(w, state));
    let mut blake = Vec::new();
    let mut input = Vec::new();
    for index in 0..n {
        let key = get(&mut p)?;
        let sides = p;
        let start = blake.len();
        let journal = changes.as_mut().filter(|_| !trace.indices.contains(&index));
        let neg = side(&mut p, &key, journal.is_some().then_some(&mut blake), &mut input)?;
        let mid = blake.len();
        let pos = side(&mut p, &key, journal.is_some().then_some(&mut blake), &mut input)?;
        trace.record(index, key, &sides[..sides.len() - p.len()], &neg, &pos)?;
        // LtHash is additive. Apply the two VM records last, exactly once,
        // using the account images read from and written to guest RAM.
        if let Some(j) = journal {
            j.record(&blake, start..mid, mid..blake.len(), &key, &neg, &pos)?;
        }
        for j in 0..1024 {
            state[j] = state[j].wrapping_sub(neg[j]).wrapping_add(pos[j]);
        }
    }
    if !p.is_empty()
        || state
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .ne(post.iter().copied())
    {
        return Err("SBNK does not reproduce post lattice".into());
    }
    if let (Some(j), Some(w)) = (changes, w) {
        j.emit(w, blake)?;
    }
    Ok(())
}

fn registry() -> Vec<(u64, &'static [u8])> {
    let mut voters: Vec<_> = REGISTRY
        .chunks_exact(121)
        .map(|b| {
            (
                u64::from_le_bytes(b[64..72].try_into().unwrap()),
                &b[72..120],
            )
        })
        .collect();
    voters.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    voters
}

// Use the epoch registry as constants. Propagate 5 * selected stake =
// 4 * total stake + unsigned slack. The outgoing carry for 644
// weighted voter bits is in [-2, 5 * 644], fitting signed 13 bits.
fn quorum(w: &mut Witness, selected: &[bool; 644], voters: &[(u64, &[u8])]) -> Result<()> {
    if voters.len() != selected.len() {
        return Err("unexpected registry size".into());
    }
    let mut total = 0u128;
    let mut signed = 0u128;
    for (&(stake, _), &voted) in voters.iter().zip(selected) {
        total += 4 * u128::from(stake);
        signed += 5 * u128::from(stake) * u128::from(voted);
    }
    let total = u64::try_from(total)?;
    let signed = u64::try_from(signed)?;
    // Below quorum the final carry cannot vanish, so the row is unsatisfied.
    let slack = signed.wrapping_sub(total);
    let mut mask = vec![0u8; 84];
    for (i, &bit) in selected.iter().enumerate() {
        mask[i / 8] |= (bit as u8) << (i % 8);
    }
    let mut spec = public_table("votor_quorum", 644, 64 + 2 * 13);
    let mut carries = [0; 2];
    let mut carry = 0i64;
    for limb in 0..3u32 {
        let mut terms = Vec::new();
        let bits = (64 - 22 * limb).min(22);
        for j in 0..bits {
            let i = limb * 22 + j;
            terms.push((646 + i, -1, j as u8));
            if total >> i & 1 != 0 {
                terms.push((1, -1, j as u8));
            }
            let mut count = 0;
            for (k, &(v, _)) in voters.iter().enumerate() {
                if v >> i & 1 != 0 {
                    terms.push((2 + k as u32, 5, j as u8));
                    count += i64::from(selected[k]);
                }
            }
            carry =
                (carry + 5 * count - ((total >> i) & 1) as i64 - ((slack >> i) & 1) as i64) >> 1;
        }
        for j in 0..13 {
            let sign = if j == 12 { -1 } else { 1 };
            if limb != 0 {
                terms.push((710 + (limb - 1) * 13 + j, sign, j as u8));
            }
            if limb != 2 {
                terms.push((710 + limb * 13 + j, -sign, (22 + j) as u8));
            }
        }
        spec.constraints.push(SparseRow::weighted(terms));
        if limb < 2 {
            carries[limb as usize] = carry as u64 & 8191;
        }
    }
    // output_table packs the 644 public bits before the application metadata.
    w.output_table(spec, 1, Some(mask), 1, move |_, r| {
        r.put(slack, 64);
        for &c in &carries {
            r.put(c, 13);
        }
    });
    Ok(())
}

/// Compute the SHA-256 digest authenticating a starting LtHash lattice.
pub fn pre_lattice_digest(pre: &[u16; 1024]) -> [u8; 32] {
    use sha2::{Digest as _, Sha256};
    Sha256::digest(pre.map(u16::to_le_bytes).as_flattened()).into()
}

/// Check a capture statement against the expected starting lattice digest.
/// The caller supplies a trusted relation and must verify the proof against
/// this same statement. The returned key alone does not fix the digest.
pub fn capture_verifier(
    srel: SrelBundle,
    statement: &[u8],
    expected_pre_lattice_digest: [u8; 32],
) -> Result<spliff_verify::VerifierKey> {
    let n_tables = srel.tables.len();
    let count_bytes = n_tables
        .checked_mul(8)
        .ok_or("too many tables in relation")?;
    if statement.len() < count_bytes {
        return Err("truncated capture statement".into());
    }
    let (mut prefix, mut counts) = statement.split_at(statement.len() - count_bytes);
    let mut offset = None;
    let mut bits = 0usize;
    for table in &srel.tables {
        let rows = usize::try_from(num(&mut counts)?)?;
        if table.name == "bank_pre_lattice" {
            if table.public_ties != 256 || rows != 1 || offset.is_some() {
                return Err("unexpected bank_pre_lattice layout".into());
            }
            offset = Some(bits);
        }
        bits = rows
            .checked_mul(table.public_ties as usize)
            .and_then(|n| bits.checked_add(n))
            .ok_or("statement bit offset overflow")?;
    }
    let bit_offset = offset.ok_or("relation missing bank_pre_lattice table")?;
    let public = take(&mut prefix, bits.div_ceil(8))?;
    if bits % 8 != 0 && public[bits / 8] >> (bits % 8) != 0 {
        return Err("nonzero public padding".into());
    }
    if take(&mut prefix, APP_DOMAIN.len())? != APP_DOMAIN {
        return Err("wrong capture statement domain".into());
    }
    let name_len = u32::from_le_bytes(get(&mut prefix)?) as usize;
    if take(&mut prefix, name_len)? != srel.name.as_bytes()
        || num(&mut prefix)? != prefix.len() as u64
    {
        return Err("invalid capture statement trailer".into());
    }
    let mut got = [0u8; 32];
    for bit in 0..256 {
        let pos = bit_offset + bit;
        if (public[pos / 8] >> (pos % 8)) & 1 != 0 {
            got[bit / 8] |= 1 << (bit % 8);
        }
    }
    if got != expected_pre_lattice_digest {
        return Err("starting lattice digest mismatch".into());
    }
    Ok(spliff_verify::VerifierKey::from_srel(srel))
}

pub fn capture(root: &Path, slot: u64) -> Result<Witness> {
    capture_with_trace(root, slot, None)
}

/// The bundled selection can be replaced by a JSON transfer sidecar.
/// Either path proves one guest execution and the rest of the bank journal.
pub fn capture_with_trace(root: &Path, slot: u64, sidecar: Option<&Path>) -> Result<Witness> {
    let selection: &[u8] = match slot {
        482653434 => include_bytes!("../fixtures/solana/spl-482653434.json"),
        482658242 => include_bytes!("../fixtures/solana/spl-482658242.json"),
        _ => return Err("unsupported slot".into()),
    };
    let custom = sidecar.map(fs::read).transpose()?;
    let mut trace = sbpf_vm::FullTrace::parse(custom.as_deref().unwrap_or(selection))?;
    let dir = root.join(format!("block-{slot}"));
    let side = fs::read(dir.join(format!("block-{slot}.footer")))?;
    if !side.starts_with(b"SOLCAP01")
        || side.get(8..16) != Some(&slot.to_le_bytes())
        || !side.ends_with(REGISTRY)
    {
        return Err("unrecognized SOLCAP footer or epoch".into());
    }
    let mut sha = Vec::new();
    let (opened, journal) = std::thread::scope(|scope| -> Result<_> {
        let journal = scope.spawn(|| fs::read(dir.join(format!("banks/block-{slot}.bank"))));
        let ledger = ledger(root, slot, &mut sha)?;
        Ok((ledger, journal.join().map_err(|_| "bank reader stopped")??))
    })?;
    let bank_hash: Digest = side[16..48].try_into()?;
    if opened.footer[1..33] != bank_hash {
        return Err("bank hash differs across sidecars".into());
    }
    let fec = opened.signatures.len();
    let mut leaders = opened.signatures;
    let certificate = if slot == 482658242 {
        let next = ledger(root, slot + 1, &mut sha)?;
        leaders.extend(next.signatures);
        let c = cert(&next.footer)?;
        if c.target != slot || c.id != opened.block_id {
            return Err("successor target mismatch".into());
        }
        c
    } else {
        cert(&opened.footer)?
    };
    let expected_target = if slot == 482658242 { slot } else { 482653432 };
    if certificate.target != expected_target {
        return Err("unexpected certificate target".into());
    }
    let claim = crypto::BlockClaim {
        slot,
        bank: bank_hash,
        id: opened.block_id,
        fec,
    };
    // Block commitments and the complete vote are public matrix inputs.
    let public = *blake3::hash(REGISTRY).as_bytes();
    let mut w = Witness::new(
        &format!("solana/{slot}/certificate/{}", certificate.target),
        &public,
    );
    let voters = registry();
    quorum(&mut w, &certificate.selected, &voters)?;
    bank(&journal, slot, bank_hash, Some(&mut w), &mut trace)?;
    w = trace.attach(w, bank_hash)?;
    crypto::signatures(&mut w, &claim, &leaders, &certificate, &voters, sha)?;
    Ok(w)
}

#[test]
fn account_tree() {
    for n in [73, 1024, 1025, 8000] {
        let data = vec![9; n];
        let mut rows = vec![];
        let x = xof(&data, &mut rows);
        let mut expected = [0; 2048];
        blake3::Hasher::new()
            .update(&data)
            .finalize_xof()
            .fill(&mut expected);
        assert!(x.into_iter().flat_map(u16::to_le_bytes).eq(expected));
        assert_eq!(rows.len(), n.div_ceil(64) + (n - 1) / 1024 + 31);
    }
}

#[test]
fn capture_statement_framing() -> Result<()> {
    let mut w = Witness::new("capture", &[42; 32]);
    quorum(&mut w, &[true; 644], &registry())?;
    let digest = pre_lattice_digest(&[0x1234; 1024]);
    let mut t = public_table("bank_pre_lattice", 256, 0);
    linear(&mut t, [(2, 1), (1, -((digest[0] & 1) as i8))]);
    w.output_table(t, 1, Some(digest.to_vec()), 1, |_, _| {});
    capture_verifier(w.srel.clone(), &w.statement, digest)?;
    let mut bad = w.statement.clone();
    bad[900usize.div_ceil(8)] ^= 1;
    assert!(capture_verifier(w.srel.clone(), &bad, digest).is_err());
    let counts = bad.len() - 16;
    bad.copy_from_slice(&w.statement);
    bad[counts..counts + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(capture_verifier(w.srel, &bad, digest).is_err());
    Ok(())
}

#[test]
fn quorum_boundary() {
    for (vote, expected) in [(true, true), (false, false)] {
        let mut w = Witness::new("test", &[]);
        quorum(&mut w, &[vote; 644], &registry()).unwrap();
        let mut metadata = Witness::new("test", &[]).statement;
        metadata.extend(1u64.to_le_bytes());
        assert_eq!(w.statement[644usize.div_ceil(8)..], metadata);
        let t = &w.srel.tables[0];
        let mut p = [0; 21];
        let mut h = vec![0; t.num_hints as usize];
        w.streams()[0].fill_batch(0, 1, &mut p, &mut h);
        let b: Vec<_> = h.iter().map(|&x| x != 0).collect();
        assert_eq!(t.check_forward_satisfies_matrix(&[vote; 644], &b), expected);
    }
}

#[test]
#[ignore = "requires SOLCAP_DIR with both mainnet slots"]
fn mainnet() -> Result<()> {
    let dir = std::env::var_os("SOLCAP_DIR").ok_or("missing SOLCAP_DIR")?;
    for slot in [482653434, 482658242] {
        let w = capture(Path::new(&dir), slot)?;
        for (id, stream) in w.streams().iter().enumerate() {
            crate::tests::check_stage1(&w, id);
            let n = stream.total_rows();
            for row in [0, n / 2, n - 1] {
                crate::tests::check_row(&w, id, row);
            }
        }
    }
    Ok(())
}
