//! Open the partial Merkle Patricia trie. Unopened siblings retain their
//! original hashes when rebuilding the state root from REVM's writes.
use super::*;
use alloy_trie::{
    nodes::{RlpNode, TrieNode},
    HashBuilder, Nibbles, TrieAccount, EMPTY_ROOT_HASH,
};
use revm::{
    database::InMemoryDB,
    state::{AccountInfo, Bytecode},
};
use std::collections::{BTreeMap, BTreeSet};

type Nodes = BTreeMap<B256, Vec<u8>>;
enum Entry {
    Hash(B256),
    Value(Vec<u8>),
}
#[derive(Default)]
struct Trie(BTreeMap<Nibbles, Entry>);

impl Trie {
    fn open(nodes: &Nodes, root: B256) -> Result<Self> {
        let mut out = Self::default();
        if root != EMPTY_ROOT_HASH {
            out.walk(nodes, Nibbles::default(), &RlpNode::word_rlp(&root))?;
        }
        Ok(out)
    }
    fn walk(&mut self, nodes: &Nodes, mut path: Nibbles, link: &RlpNode) -> Result<()> {
        let bytes = if let Some(h) = link.as_hash() {
            let Some(node) = nodes.get(&h) else {
                self.0.insert(path, Entry::Hash(h));
                return Ok(());
            };
            node.as_slice()
        } else {
            link.as_slice()
        };
        match alloy_rlp::decode_exact::<TrieNode>(bytes)? {
            TrieNode::Branch(b) if path.len() < 64 => {
                for (i, child) in b.as_ref().children() {
                    if let Some(c) = child {
                        let mut p = path;
                        p.push(i);
                        self.walk(nodes, p, c)?;
                    }
                }
            }
            TrieNode::Extension(e) if !e.key.is_empty() && path.len() + e.key.len() < 64 => {
                path.extend(&e.key);
                self.walk(nodes, path, &e.child)?;
            }
            TrieNode::Leaf(l) if path.len() + l.key.len() == 64 => {
                path.extend(&l.key);
                self.0.insert(path, Entry::Value(l.value));
            }
            _ => return Err("invalid state trie path".into()),
        }
        Ok(())
    }
    fn get<T: alloy_rlp::Decodable>(&self, key: Nibbles) -> Result<Option<T>> {
        match self.0.range(..=key).next_back() {
            Some((k, Entry::Value(v))) if k == &key => Ok(Some(alloy_rlp::decode_exact(v)?)),
            Some((k, Entry::Hash(_))) if key.starts_with(k) => {
                Err("state path missing from recording".into())
            }
            _ => Ok(None),
        }
    }
    fn update<T: alloy_rlp::Encodable>(&mut self, k: Nibbles, v: Option<T>) {
        if let Some(value) = v {
            self.0.insert(k, Entry::Value(alloy_rlp::encode(value)));
        } else {
            self.0.remove(&k);
        }
    }
    fn root(&self) -> B256 {
        let mut out = HashBuilder::default();
        for (&k, v) in &self.0 {
            match v {
                Entry::Hash(h) => out.add_branch(k, *h, false),
                Entry::Value(b) => out.add_leaf(k, b),
            }
        }
        out.root()
    }
}

// Public EIP-1186 nodes missing from the original tracer set. These
// are ordinary hash preimages, never trusted account values or roots.
fn supplement(number: u64) -> &'static [u8] {
    macro_rules! blocks {
        ($($n:literal),*) => { match number {
            $($n => include_bytes!(concat!("../../fixtures/osaka/", stringify!($n), ".nodes")),)*
            _ => &[],
        } };
    }
    blocks!(26652317, 26661076, 26664656, 26664657, 26664658, 26664659,
            26664660, 26664661, 26664662, 26664663, 26664664, 26664665)
}

fn records(path: &Path, codes: bool, trace: &mut Trace) -> Result<Nodes> {
    parse(&fs::read(path)?, codes, true, trace)
}

fn parse(mut raw: &[u8], codes: bool, ordered: bool, trace: &mut Trace) -> Result<Nodes> {
    let mut result = Nodes::new();
    while !raw.is_empty() {
        let start = raw;
        let payload = alloy_rlp::Header::decode_bytes(&mut raw, !codes)?;
        let b = if codes {
            payload
        } else {
            &start[..start.len() - raw.len()]
        };
        let hash = keccak256(b);
        if ordered && result.last_key_value().is_some_and(|(last, _)| *last >= hash)
        {
            return Err("non-canonical ethcap ordering".into());
        }
        if !codes {
            let kind = match alloy_rlp::decode_exact::<TrieNode>(b)? {
                TrieNode::Branch(_) => 0,
                TrieNode::Extension(_) => 1,
                TrieNode::Leaf(_) => 2,
                _ => return Err("empty MPT node".into()),
            };
            trace.nodes.push((hash, kind, b.len()));
        }
        trace.hash(b);
        result.insert(hash, b.to_vec());
    }
    Ok(result)
}
fn key(x: impl AsRef<[u8]>) -> Nibbles {
    Nibbles::unpack(keccak256(x))
}

pub(super) struct State {
    accounts: Trie,
    slots: BTreeMap<Address, Trie>,
    post: Trie,
    loaded: BTreeSet<(Address, U256)>,
}
impl State {
    pub fn load(
        dir: &Path,
        f: &Fixture,
        json: &Value,
        db: &mut InMemoryDB,
        trace: &mut Trace,
    ) -> Result<Self> {
        let codes = records(&dir.join("codes.bin"), true, trace)?;
        let mut nodes = records(&dir.join("pre.nodes"), false, trace)?;
        // Only content-addressed nodes are imported. Both roots still come
        // from the linked headers and all reads must have an authenticated path.
        nodes.extend(parse(supplement(f.number), false, false, trace)?);
        let mut loaded = BTreeSet::new();
        let accounts = Trie::open(&nodes, f.roots[0].into())?;
        let mut slots = BTreeMap::new();
        for account in json["touched"].as_array().ok_or("missing touched set")? {
            let addr: Address = text(&account["address"])?.parse()?;
            let old = accounts.get::<TrieAccount>(key(addr))?;
            let mut storage = Trie::default();
            if let Some(a) = old {
                let code = if a.code_hash == alloy_trie::KECCAK_EMPTY {
                    Bytecode::default()
                } else {
                    Bytecode::new_raw_checked(
                        codes
                            .get(&a.code_hash)
                            .ok_or("code missing from recording")?
                            .clone()
                            .into(),
                    )?
                };
                db.insert_account_info(
                    addr,
                    AccountInfo::new(a.balance, a.nonce, a.code_hash, code),
                );
                storage = Trie::open(&nodes, a.storage_root)?;
            } else {
                db.load_account(addr)?;
            }
            for v in account["slots"].as_array().ok_or("missing storage keys")? {
                let k: B256 = text(v)?.parse()?;
                let val = storage.get::<U256>(key(k))?.unwrap_or_default();
                let slot = U256::from_be_bytes(k.0);
                loaded.insert((addr, slot));
                db.insert_account_storage(addr, slot, val)?;
            }
            if slots.insert(addr, storage).is_some() {
                return Err("duplicate account".into());
            }
        }
        nodes.extend(records(&dir.join("post.nodes"), false, trace)?);
        let post = Trie::open(&nodes, f.roots[2].into())?;
        if post.root() != B256::from(f.roots[2]) || accounts.root() != B256::from(f.roots[0]) {
            return Err("invalid state trie root".into());
        }
        Ok(Self {
            accounts,
            slots,
            post,
            loaded,
        })
    }
    pub fn finish(mut self, db: &InMemoryDB, f: &Fixture, trace: &mut Trace) -> Result<()> {
        for (&addr, d) in &db.cache.accounts {
            let k = key(addr);
            let old = self.accounts.get::<TrieAccount>(k)?;
            // REVM's fallback database reports absent accounts and zero
            // slots. Require proofs of absence for every such cache miss.
            let mut storage = match self.slots.remove(&addr) {
                Some(storage) => storage,
                None if old.is_none() => Trie::default(),
                None => return Err(format!("unrecorded nonempty account {addr}").into()),
            };
            for s in d.storage.keys() {
                if !self.loaded.contains(&(addr, *s))
                    && storage.get::<U256>(key(s.to_be_bytes::<32>()))?.is_some() {
                    return Err(format!("unrecorded nonzero storage at {addr} slot {s}").into());
                }
            }
            let new = if let Some(a) = d.info().filter(|a| !a.is_empty()) {
                for (s, &v) in &d.storage {
                    let slot = key(s.to_be_bytes::<32>());
                    storage.update(slot, (!v.is_zero()).then_some(v));
                }
                Some(TrieAccount::new(
                    a.nonce,
                    a.balance,
                    storage.root(),
                    a.code_hash,
                ))
            } else {
                None
            };
            if new != self.post.get::<TrieAccount>(k)? {
                return Err(format!(
                    "post-state mismatch at {addr} old {old:?} computed {new:?} expected {:?}",
                    self.post.get::<TrieAccount>(k)?
                )
                .into());
            }
            self.accounts.update(k, new);
            trace
                .accounts
                .push((addr, old.unwrap_or_default(), new.unwrap_or_default()));
        }
        trace.accounts.sort_by_key(|a| a.0);
        if self.accounts.root() != B256::from(f.roots[2]) {
            return Err("computed post-state root differs from header".into());
        }
        Ok(())
    }
}
