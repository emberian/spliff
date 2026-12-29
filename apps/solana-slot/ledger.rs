//! Bind the capture sidecars to the signed, independently opened data shreds.
use super::*;
use ed25519_dalek::Signature;
use std::{ops::Range, path::Path};

pub type Hash = [u8; 32];
// Capture each SHA compression exactly where the ledger, PDA and bank code
// use it. A row contains the input chaining value, 16 words, and the next CV.
// Keep each hash chain intact, independent of which worker finishes first.
// Canonical order stabilizes the compressed layout and the resident leaf size.
type ShaChain = Vec<[u32; 32]>;
static SHA_ROWS: std::sync::Mutex<Vec<ShaChain>> = std::sync::Mutex::new(Vec::new());
pub fn take_rows() -> Vec<[u32; 32]> {
    let mut chains = std::mem::take(&mut *SHA_ROWS.lock().unwrap());
    chains.sort_unstable();
    let mut rows = Vec::with_capacity(chains.iter().map(Vec::len).sum());
    for chain in chains {
        rows.extend(chain);
    }
    rows
}
pub fn hash(parts: &[&[u8]]) -> Hash {
    let bytes: usize = parts.iter().map(|p| p.len()).sum();
    let mut padded = Vec::with_capacity((bytes + 9).next_multiple_of(64));
    for p in parts {
        padded.extend_from_slice(p);
    }
    padded.push(128);
    padded.resize((bytes + 9).next_multiple_of(64) - 8, 0);
    padded.extend_from_slice(&(8 * bytes as u64).to_be_bytes());
    let mut cv: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut rows = Vec::with_capacity(padded.len() / 64);
    for chunk in padded.as_chunks::<64>().0 {
        let mut row = [0; 32];
        row[..8].copy_from_slice(&cv);
        for (dst, src) in row[8..24].iter_mut().zip(chunk.as_chunks::<4>().0) {
            *dst = u32::from_be_bytes(*src);
        }
        sha2::block_api::compress256(&mut cv, std::slice::from_ref(chunk));
        row[24..].copy_from_slice(&cv);
        rows.push(row);
    }
    SHA_ROWS.lock().unwrap().push(rows);
    let mut out = [0; 32];
    for (chunk, x) in out.chunks_exact_mut(4).zip(cv) {
        chunk.copy_from_slice(&x.to_be_bytes());
    }
    out
}
pub fn hex(a: &[u8]) -> String {
    a.iter().map(|x| format!("{x:02x}")).collect()
}
pub fn short(s: &mut &[u8]) -> usize {
    u16::from_le_bytes(take(s, 2).try_into().unwrap()) as usize
}
pub fn num(s: &mut &[u8]) -> u64 {
    u64::from_le_bytes(take(s, 8).try_into().unwrap())
}
pub fn digest(s: &mut &[u8]) -> Hash {
    take(s, 32).try_into().unwrap()
}

static PATH_ROWS: std::sync::Mutex<Vec<[u8; 81]>> = std::sync::Mutex::new(Vec::new());
pub fn take_paths() -> Vec<[u8; 81]> {
    std::mem::take(&mut *PATH_ROWS.lock().unwrap())
}
fn path_step(cur: &Hash, sib: &Hash, swap: bool) -> Hash {
    let (l, r) = if swap { (sib, cur) } else { (cur, sib) };
    let mut row = [0; 81];
    row[..20].copy_from_slice(&cur[..20]);
    row[20..40].copy_from_slice(&sib[..20]);
    row[40] = swap as u8;
    row[41..61].copy_from_slice(&l[..20]);
    row[61..].copy_from_slice(&r[..20]);
    PATH_ROWS.lock().unwrap().push(row);
    node(l, r)
}
fn tree(mut level: Vec<Hash>, node: impl Fn(&Hash, &Hash) -> Hash) -> Hash {
    assert!(!level.is_empty());
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|c| node(&c[0], c.get(1).unwrap_or(&c[0])))
            .collect();
    }
    level[0]
}
fn node(l: &Hash, r: &Hash) -> Hash {
    hash(&[b"\x01SOLANA_MERKLE_SHREDS_NODE", &l[..20], &r[..20]])
}
// getSlotLeaders records supplied with these captures. Both successors in
// the same leader run use the same key. Do not extrapolate to another run.
pub struct Opened {
    pub slot: u64,
    pub parent: u64,
    pub parent_id: Hash,
    pub block_id: Hash,
    pub last: Hash,
    pub version: u16,
    pub fec: usize,
    pub footer: Vec<u8>,
    pub components: Vec<Vec<u8>>,
    pub inclusion: Vec<u8>,
    pub packets: Vec<u8>,
}
pub fn open(root: &Path, slot: u64, mutation: &str) -> Opened {
    let mut file = fs::read(root.join(format!("blocks/shreds-{slot}.bin"))).unwrap();
    if mutation == "shred_sibling" {
        file[2 + 1083] ^= 1;
    }
    if mutation == "leader" {
        file[2] ^= 1;
    }
    if mutation == "fec_chain" {
        file[32 * 1205 + 2 + 1051] ^= 1;
    }
    assert_eq!(file.len() % (1205 * 32), 0, "incomplete FEC");
    let fec = file.len() / (1205 * 32);
    assert!(fec >= 3);
    let vk = wire::leader(slot).expect("known leader");
    let version = u16::from_le_bytes(file[79..81].try_into().unwrap());
    let offset = u16::from_le_bytes(file[85..87].try_into().unwrap());
    assert!(offset > 0 && version == 50093);
    let parent = slot.checked_sub(offset.into()).unwrap();
    let sets: Vec<_> = file
        .par_chunks_exact(1205 * 32)
        .enumerate()
        .map(|(k, set)| {
            let mut root = None;
            let mut data = Vec::new();
            let mut complete = false;
            let chain: &[u8] = &set[1053..1085];
            let sig = &set[2..66];
            for (j, packet) in set.chunks_exact(1205).enumerate() {
                let mut s = packet;
                assert_eq!(short(&mut s), 1203);
                assert_eq!(&s[..64], sig, "inconsistent FEC signature");
                let mut hdr = &s[64..88];
                // Both captures use chained data shreds, six siblings, no retransmitter.
                assert_eq!(take(&mut hdr, 1), [0x96]);
                assert_eq!(num(&mut hdr), slot);
                assert_eq!(word(&mut hdr) as usize, k * 32 + j);
                assert_eq!(short(&mut hdr), version as usize);
                assert_eq!(word(&mut hdr) as usize, k * 32);
                assert_eq!(short(&mut hdr), offset as usize);
                let flags = take(&mut hdr, 1)[0];
                assert_eq!(flags & 128 != 0, k + 1 == fec && j == 31, "LAST_IN_SLOT");
                complete = flags & 64 != 0;
                assert!(!complete || j == 31);
                let end = short(&mut hdr);
                assert!((88..=1051).contains(&end) && s[end..1051].iter().all(|&x| x == 0));
                data.extend_from_slice(&s[88..end]);
                assert_eq!(&s[1051..1083], chain, "FEC link");
                let mut d = hash(&[b"\0SOLANA_MERKLE_SHREDS_LEAF", &s[64..1083]]);
                for (b, sibling) in s[1083..].chunks_exact(20).enumerate() {
                    let mut sib = [0; 32];
                    sib[..20].copy_from_slice(sibling);
                    d = path_step(&d, &sib, j >> b & 1 != 0);
                }
                assert_eq!(*root.get_or_insert(d), d, "FEC Merkle opening");
            }
            let d = root.unwrap();
            vk.verify_strict(&d, &Signature::from_slice(sig).unwrap())
                .expect("leader signature");
            (d, <Hash>::try_from(chain).unwrap(), data, complete)
        })
        .collect();
    let mut parts = Vec::new();
    let mut buf = Vec::new();
    let mut roots = Vec::new();
    for (d, chain, data, end) in sets {
        if let Some(prev) = roots.last() {
            assert_eq!(*prev, chain, "FEC chain");
        }
        roots.push(d);
        buf.extend_from_slice(&data);
        if end {
            parts.push(std::mem::take(&mut buf));
        }
    }
    assert!(buf.is_empty() && parts.len() >= 3);
    let mut header = &parts[0][..];
    assert_eq!(
        take(&mut header, 14),
        [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 41, 0, 1]
    );
    assert_eq!(num(&mut header), parent);
    let parent_id = digest(&mut header);
    assert!(header.is_empty());
    let last = *roots.last().unwrap();
    let mut inclusion = u16::try_from(fec).unwrap().to_le_bytes().to_vec();
    for (root, set) in roots.iter().zip(file.chunks_exact(1205 * 32)) {
        inclusion.extend_from_slice(root);
        inclusion.extend_from_slice(&set[2..66]);
    }
    for i in [0, 32 * (fec - 2), 32 * (fec - 1), 32 * fec - 1] {
        let packet = &file[i * 1205 + 66..(i + 1) * 1205];
        let used = wire::packet_bytes(packet).unwrap();
        inclusion.extend_from_slice(&packet[..used]);
        inclusion.extend_from_slice(&packet[987..]);
    }
    roots.push(hash(&[
        &parent.to_le_bytes(),
        &parent_id,
        &(fec as u32).to_le_bytes(),
    ]));
    let block_id = tree(roots, node);
    parts.remove(0);
    let foot = parts.remove(parts.len() - 2);
    let mut s = &foot[..];
    assert_eq!(take(&mut s, 11), [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]);
    assert_eq!(short(&mut s), s.len());
    assert!(s[0] == 1 && parts.last().unwrap().len() == 56);
    Opened {
        slot,
        parent,
        parent_id,
        block_id,
        last,
        version,
        fec,
        footer: s.to_vec(),
        components: parts,
        inclusion,
        packets: file,
    }
}

pub struct Entries {
    pub txs: Vec<VersionedTransaction>,
    pub entries: Vec<Range<usize>>,
    pub poh_inputs: Vec<[u8; 64]>,
    pub sigs: u64,
    pub versions: [usize; 3],
}
pub fn entries(
    o: &Opened,
    wire: &[u8],
    entries: &[u8],
    mut poh: Hash,
    expected: Hash,
    mutation: &str,
) -> Entries {
    let mut w = wire;
    let mut e = entries;
    assert_eq!(take(&mut w, 8), b"SVMWIRE1");
    assert_eq!(take(&mut e, 8), b"SOLENT01");
    let count = word(&mut e) as usize;
    let mut spans = Vec::new();
    let mut poh_inputs = Vec::with_capacity(count);
    let mut txs = Vec::new();
    let mut sigs = 0;
    let mut versions = [0; 3];
    if mutation == "poh" {
        poh[0] ^= 1;
    }
    for (k, component) in o.components.iter().enumerate() {
        let mut s = &component[..];
        let n = num(&mut s);
        assert!(n > 0);
        for _ in 0..n {
            let steps = num(&mut s);
            // Alpenglow captures have one hash per entry, including the last tick.
            assert_eq!(steps, 1);
            assert_eq!(num(&mut e), steps);
            let claimed = digest(&mut s);
            assert_eq!(digest(&mut e), claimed);
            let m = num(&mut s);
            assert_eq!(word(&mut e) as u64, m);
            assert_eq!(m == 0, k + 1 == o.components.len());
            let start = txs.len();
            let mut leaves = Vec::new();
            for _ in 0..m {
                let length = short(&mut w);
                let raw = take(&mut w, length);
                assert!(
                    take(&mut s, length) == raw,
                    "wire and shred transaction differ"
                );
                let tx: VersionedTransaction = wincode::deserialize(raw).expect("transaction");
                assert!(wincode::serialize(&tx).unwrap() == raw);
                tx.sanitize().unwrap();
                let i = if raw[0] == 0x81 {
                    2
                } else if raw[1 + 64 * tx.signatures.len()] & 128 != 0 {
                    1
                } else {
                    0
                };
                versions[i] += 1;
                for sig in &tx.signatures {
                    leaves.push(hash(&[&[0], sig.as_ref()]));
                    sigs += 1;
                }
                txs.push(tx);
            }
            poh = if m > 0 {
                spans.push(start..txs.len());
                let mix = tree(leaves, |a, b| hash(&[&[1], a, b]));
                let mut pair = [0; 64];
                pair[..32].copy_from_slice(&poh);
                pair[32..].copy_from_slice(&mix);
                poh_inputs.push(pair);
                hash(&[&poh, &mix])
            } else {
                hash(&[&poh])
            };
            assert_eq!(poh, claimed, "PoH step {}", spans.len());
        }
        assert!(s.is_empty(), "data after entries");
    }
    assert!(
        e.is_empty() && w.is_empty() && spans.len() + 1 == count,
        "unconsumed sidecar"
    );
    assert_eq!(poh, expected);
    Entries {
        txs,
        entries: spans,
        poh_inputs,
        sigs,
        versions,
    }
}
