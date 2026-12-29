//! Reconstruct the entire account lattice delta in the SBNK record.
use super::*;
use ledger::{digest, hash, num, Hash};
use solana_account::AccountSharedData;

#[derive(Clone, Copy)]
struct Side<'a> {
    lamports: u64,
    owner: Hash,
    executable: u8,
    data: &'a [u8],
}
fn decode<'a>(s: &mut &'a [u8]) -> Option<Side<'a>> {
    match take(s, 1)[0] {
        0 => None,
        1 => {
            let lamports = num(s);
            let owner = digest(s);
            let executable = take(s, 1)[0];
            assert!(executable <= 1);
            let len = num(s) as usize;
            Some(Side {
                lamports,
                owner,
                executable,
                data: take(s, len),
            })
        }
        _ => panic!("invalid bank account marker"),
    }
}
fn matches(side: Option<Side>, acc: Option<&AccountSharedData>) -> bool {
    match (
        side.filter(|v| v.lamports != 0),
        acc.filter(|v| v.lamports() != 0),
    ) {
        (None, None) => true,
        (Some(v), Some(a)) => {
            v.lamports == a.lamports()
                && v.owner == a.owner().to_bytes()
                && v.executable == a.executable() as u8
                && v.data == a.data()
        }
        _ => false,
    }
}
extern "C" {
    fn slot_account_xof(
        input: *const u8,
        len: usize,
        out: *mut u8,
        rows: *mut [u32; 48],
        count: usize,
    ) -> usize;
}

// Each chunk has a compression per block. A tree with c chunks needs c-1
// parents, and the root compression is replaced by 32 XOF blocks.
fn compressions(value: Option<Side>) -> usize {
    value.filter(|a| a.lamports != 0).map_or(0, |a| {
        let n = a.data.len() + 73;
        n.div_ceil(64) + (n - 1) / 1024 + 31
    })
}
fn account_hash(key: &Address, value: Option<Side>, rows: &mut [[u32; 48]]) -> [u8; 2048] {
    let mut bytes = [0; 2048];
    let Some(x) = value.filter(|x| x.lamports != 0) else {
        return bytes;
    };
    let mut source = Vec::with_capacity(73 + x.data.len());
    source.extend_from_slice(&x.lamports.to_le_bytes());
    source.extend_from_slice(x.data);
    source.push(x.executable);
    source.extend_from_slice(&x.owner);
    source.extend_from_slice(key.as_ref());
    let n = unsafe {
        slot_account_xof(
            source.as_ptr(),
            source.len(),
            bytes.as_mut_ptr(),
            rows.as_mut_ptr(),
            rows.len(),
        )
    };
    assert_eq!(n, 0, "missing BLAKE3 compression");
    let mut expected = [0; 2048];
    blake3::Hasher::new()
        .update(&source)
        .finalize_xof()
        .fill(&mut expected);
    assert!(expected == bytes, "account XOF");
    bytes
}
fn packed(x: &[u8]) -> u64 {
    u64::from_le_bytes(x.try_into().unwrap())
}
pub struct Bank<'a> {
    pub post: Hash,
    pub pre_lattice: Vec<u8>,
    pub post_lattice: Vec<u8>,
    pub b3: Vec<[u32; 48]>,
    pub transitions: Vec<[u64; 4]>,
    changes: HashMap<Address, Option<Side<'a>>>,
}
impl<'a> Bank<'a> {
    pub fn read(
        mut s: &'a [u8],
        bank: &[u8],
        svm: &LiteSVM,
        sigs: u64,
        expected: Hash,
        mutation: &str,
    ) -> Self {
        assert_eq!(take(&mut s, 8), b"SBNK\x01\0\0\0");
        assert_eq!(num(&mut s), val(bank, 4));
        assert_eq!(num(&mut s), val(bank, 5));
        assert_eq!(num(&mut s), 0);
        let parent = digest(&mut s);
        assert_eq!(parent, bytes(bank, 11));
        let poh = digest(&mut s);
        assert_eq!(poh, bytes(bank, 10));
        let claimed = digest(&mut s);
        assert_eq!(num(&mut s), sigs);
        let pre = take(&mut s, 2048);
        assert!(pre == bytes(bank, 12), "parent LtHash mismatch");
        let post = take(&mut s, 2048);
        let mut rows = Vec::new();
        let mut changes = HashMap::new();
        for _ in 0..num(&mut s) {
            let k = Address::new_from_array(digest(&mut s));
            let before = decode(&mut s);
            let after = decode(&mut s);
            assert!(
                matches(before, svm.accounts_db().inner.get(&k)),
                "wrong preimage for {k}"
            );
            assert!(changes.insert(k, after).is_none(), "duplicate SBNK key");
            rows.push((k, before, after));
        }
        assert!(s.is_empty(), "trailing SBNK bytes");
        let count = rows
            .iter()
            .map(|(_, a, b)| compressions(*a) + compressions(*b))
            .sum();
        let mut b3 = vec![[0; 48]; count];
        let mut remaining = b3.as_mut_slice();
        let mut jobs = Vec::with_capacity(rows.len());
        for &(key, before, after) in &rows {
            let (a, rest) = remaining.split_at_mut(compressions(before));
            let (b, rest) = rest.split_at_mut(compressions(after));
            jobs.push((key, before, after, a, b));
            remaining = rest;
        }
        assert!(remaining.is_empty());
        let pairs: Vec<_> = jobs
            .into_par_iter()
            .map(|(key, before, after, a, b)| {
                (account_hash(&key, before, a), account_hash(&key, after, b))
            })
            .collect();
        if mutation == "blake3" {
            b3[0][32] ^= 1;
        }
        let mut transitions = Vec::with_capacity(256 * rows.len());
        let mut next: [u8; 2048] = pre.try_into().unwrap();
        for (prior, updated) in pairs {
            for ((work, neg), pos) in next
                .chunks_exact_mut(8)
                .zip(prior.chunks_exact(8))
                .zip(updated.chunks_exact(8))
            {
                let old = packed(work);
                for i in (0..8).step_by(2) {
                    let lane = |b: &[u8]| u16::from_le_bytes([b[i], b[i + 1]]);
                    let v = lane(work).wrapping_sub(lane(neg)).wrapping_add(lane(pos));
                    work[i..i + 2].copy_from_slice(&v.to_le_bytes());
                }
                transitions.push([old, packed(neg), packed(pos), packed(work)]);
            }
        }
        if mutation == "account_delta" {
            next[0] ^= 1;
        }
        assert!(next == post, "account lattice delta");
        let inner = hash(&[&parent, &sigs.to_le_bytes(), &poh]);
        let mut post = hash(&[&inner, &next]);
        assert_eq!(post, claimed, "SBNK bank hash");
        if mutation == "bank_join" {
            post[0] ^= 1;
        }
        assert_eq!(post, expected, "footer bank hash");
        Self {
            post,
            pre_lattice: pre.to_vec(),
            post_lattice: next.to_vec(),
            b3,
            changes,
            transitions,
        }
    }

    pub fn compare(
        &self,
        base: &LiteSVM,
        svm: &LiteSVM,
        writable: &HashSet<Address>,
        mutation: &str,
    ) -> (usize, usize) {
        let mut n = 0;
        for k in writable {
            let now = svm.accounts_db().inner.get(k);
            if let Some(post) = self.changes.get(k) {
                assert!(matches(*post, now), "postimage mismatch for {k}");
                n += 1;
            } else {
                let start = base
                    .accounts_db()
                    .inner
                    .get(k)
                    .filter(|a| a.lamports() != 0);
                assert!(
                    start == now.filter(|a| a.lamports() != 0),
                    "missing bank change for {k}"
                );
            }
        }
        for (k, a) in &base.accounts_db().inner {
            if !writable.contains(k) {
                let mut altered;
                let old = if mutation == "untouched" {
                    use solana_account::WritableAccount;
                    altered = a.clone();
                    altered.set_lamports(a.lamports() ^ 1);
                    &altered
                } else {
                    a
                };
                assert!(
                    execution::same_account(Some(old), svm.accounts_db().inner.get(k)),
                    "untouched account"
                );
            }
        }
        (self.changes.len(), n)
    }
}
