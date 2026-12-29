//! Private witness-side checks for SOLCAP01 registries and FastFinal certificates.
use super::*;
use blst::{
    min_pk::{AggregatePublicKey, PublicKey, Signature},
    BLST_ERROR,
};
use ledger::{digest, hash, hex, num, short, Hash, Opened};
use serde_json::{json, Value};

pub struct Registry {
    rows: Vec<(u64, [u8; 48], PublicKey)>,
    pub root: Hash,
    total: u64,
}
pub fn registry(side: &[u8], bank: &[u8], o: &Opened, mutation: &str) -> Registry {
    assert_eq!(o.slot / epoch::SLOTS, epoch::EPOCH);
    assert_eq!(o.version, epoch::VERSION);
    let mut s = side;
    assert_eq!(take(&mut s, 8), b"SOLCAP01");
    assert_eq!(num(&mut s), o.slot);
    let mut footer = o.footer.as_slice();
    assert_eq!(take(&mut footer, 1), [1]);
    assert_eq!(digest(&mut s), digest(&mut footer), "sidecar bank hash");
    assert_eq!(take(&mut s, 1), [1]);
    for size in [2048, 8] {
        match take(&mut s, 1)[0] {
            0 => (),
            1 => {
                take(&mut s, size);
            }
            _ => panic!("invalid option"),
        }
    }
    assert_eq!(take(&mut s, 1), [1]);
    assert_eq!(num(&mut s), num(&mut footer));
    for _ in 0..2 {
        match take(&mut s, 1)[0] {
            0 => (),
            1 => {
                num(&mut s);
                let n = word(&mut s);
                take(&mut s, 2 * n as usize);
            }
            _ => panic!("invalid certificate option"),
        }
    }
    let count = word(&mut s) as usize;
    assert!(count == epoch::VOTERS && s.len() == 121 * count);
    let voters: Vec<_> = fields(bank).filter(|e| e.0 == 18).map(|e| e.2).collect();
    assert_eq!(voters.len(), count);
    let mut identities = HashSet::new();
    let mut keys = HashSet::new();
    let mut votes = HashSet::new();
    let mut total = 0u64;
    let mut raw = Vec::new();
    let mut registry = s.to_vec();
    if mutation == "registry" {
        registry[64] ^= 1;
    }
    for (r, v) in registry.chunks_exact(121).zip(voters) {
        assert_eq!(&r[..32], bytes(v, 1));
        assert_eq!(&r[32..64], bytes(v, 2));
        let stake = u64::from_le_bytes(r[64..72].try_into().unwrap());
        assert_eq!(stake, val(v, 3), "epoch stake");
        let k: [u8; 48] = r[72..120].try_into().unwrap();
        assert!(
            stake > 0
                && r[120] == 1
                && votes.insert(&r[..32])
                && identities.insert(&r[32..64])
                && keys.insert(k)
        );
        total = total.checked_add(stake).unwrap();
        raw.push((stake, k));
    }
    let root = hash(&[
        b"solcap/epoch-voters/v1",
        &(o.slot / 432000).to_le_bytes(),
        &o.version.to_le_bytes(),
        &(count as u32).to_le_bytes(),
        &registry,
    ]);
    raw.sort_unstable_by(|(a, x), (b, y)| b.cmp(a).then(x.cmp(y)));
    let rows = raw
        .into_par_iter()
        .map(|(stake, k)| {
            let pk = PublicKey::key_validate(&k).expect("invalid validator public key");
            assert_eq!(pk.to_bytes(), k);
            (stake, k, pk)
        })
        .collect();
    Registry { rows, root, total }
}
pub struct Final {
    pub slot: u64,
    pub id: Hash,
    pub signers: usize,
    pub stake: u64,
    pub message: Vec<u8>,
    pub signature: [u8; 96],
    pub selected: Vec<u8>,
    pub sum: [u8; 48],
}
impl Registry {
    pub fn check(&self, o: &Opened, mutation: &str) -> Final {
        let mut s = &o.footer[41..];
        let agent = take(&mut s, 1)[0];
        take(&mut s, agent as usize);
        assert_eq!(take(&mut s, 1), [1], "missing final certificate");
        let slot = num(&mut s);
        assert!(slot < o.slot && slot / 432000 == o.slot / 432000);
        let id = digest(&mut s);
        if slot == o.parent {
            assert_eq!(id, o.parent_id);
        }
        let mut signature: [u8; 96] = take(&mut s, 96).try_into().unwrap();
        let len = short(&mut s);
        let mut b = take(&mut s, len);
        assert_eq!(take(&mut s, 1), [0], "only fast finality supported");
        assert_eq!(take(&mut b, 1), [0], "base-2 bitmap");
        let bits = short(&mut b);
        assert!(bits != 0 && bits <= self.rows.len() && b.len() == bits.div_ceil(8));
        assert_eq!(
            b[b.len() - 1] >> ((bits - 1) % 8),
            1,
            "noncanonical rank bitmap"
        );
        let mut selected = vec![0u8; self.rows.len()];
        let mut stake = 0u64;
        let mut keys = Vec::new();
        for (rank, (weight, _, pk)) in self.rows.iter().enumerate() {
            if rank < bits && (b[rank / 8] >> (rank % 8)) & 1 != 0 && mutation != "sub_quorum" {
                keys.push(pk);
                stake = stake.checked_add(*weight).unwrap();
                selected[rank] = 1;
            }
        }
        assert!(epoch::fast_quorum(stake, self.total), "sub-quorum stake");
        let sum = AggregatePublicKey::aggregate(&keys, false)
            .unwrap()
            .to_public_key();
        sum.validate().unwrap();
        let mut message = epoch::vote(slot, &id, o.version).to_vec();
        if mutation == "bls_message" {
            message[9] ^= 1;
        }
        if mutation == "bls_signature" {
            signature[1] ^= 1;
        }
        let sig = Signature::sig_validate(&signature, true).expect("invalid BLS signature");
        assert_eq!(sig.to_bytes(), signature);
        let dst = epoch::DST;
        assert_eq!(
            sig.verify(true, &message, dst, &[], &sum, true),
            BLST_ERROR::BLST_SUCCESS,
            "Votor signature"
        );
        Final {
            slot,
            id,
            signers: keys.len(),
            stake,
            signature,
            message,
            selected,
            sum: sum.to_bytes(),
        }
    }
    pub fn report(&self, cert: &Final) -> Value {
        json!({"slot":cert.slot,"block_id":hex(&cert.id),"signers":cert.signers,"stake":cert.stake,
            "total":self.total,"validators":self.rows.len()})
    }
}

pub type Wide = [u64; 40];
pub struct Arithmetic {
    pub wide: Vec<Wide>,
    pub quorum: Vec<[u64; 8]>,
}
impl Arithmetic {
    pub fn extend(&mut self, other: Self) {
        self.wide.extend(other.wide);
        self.quorum.extend(other.quorum);
    }
}
extern "C" {
    fn slot_pairing(
        keys: *const [u8; 48],
        stakes: *const u64,
        selected: *const u8,
        voters: usize,
        msg: *const u8,
        sig: *const u8,
        aggregate: *const u8,
        expected: u64,
        dst: *mut Wide,
        capacity: usize,
        quorum: *mut [u64; 8],
        mutation: *const std::ffi::c_char,
    ) -> usize;
}
impl Registry {
    pub fn arithmetic(&self, cert: &Final, mutation: &str) -> Arithmetic {
        let stakes: Vec<_> = self.rows.iter().map(|r| r.0).collect();
        let keys: Vec<_> = self.rows.iter().map(|r| r.1).collect();
        let fault = std::ffi::CString::new(mutation).unwrap();
        assert_eq!(cert.message.len(), 43);
        assert_eq!(cert.selected.len(), keys.len());
        let mut rows = vec![[0; 40]; 32768];
        let mut quorum = vec![[0; 8]; keys.len() * 13];
        // All inputs are contiguous and live for the entire synchronous call.
        let n = unsafe {
            slot_pairing(
                keys.as_ptr(),
                stakes.as_ptr(),
                cert.selected.as_ptr(),
                keys.len(),
                cert.message.as_ptr(),
                cert.signature.as_ptr(),
                cert.sum.as_ptr(),
                cert.stake,
                rows.as_mut_ptr(),
                rows.len(),
                quorum.as_mut_ptr(),
                fault.as_ptr(),
            )
        };
        assert!(n > 0 && n <= rows.len(), "pairing trace");
        rows.truncate(n);
        Arithmetic { wide: rows, quorum }
    }
}

// This is an independent comparison against the human-readable export. All
// authorization decisions above use the binary ledger and the stake table.
pub fn crosscheck(doc: &Value, o: &Opened, cert: &Final, tx_count: usize, poh: Hash) {
    let base58 = |b: &[u8]| bs58::encode(b).into_string();
    assert_eq!(doc["slot"], o.slot);
    assert_eq!(doc["parent_slot"], o.parent);
    assert_eq!(doc["shred_version"], o.version);
    assert_eq!(doc["data_shreds"], o.fec * 32);
    assert_eq!(doc["transactions"], tx_count);
    assert_eq!(doc["last_batch_root"], base58(&o.last));
    assert_eq!(doc["blockhash"], base58(&poh));
    let header = &doc["markers"][0]["header"];
    assert_eq!(header["parent_slot"], o.parent);
    assert_eq!(header["parent_block_id"], base58(&o.parent_id));
    let f = &doc["markers"][1]["footer"];
    assert_eq!(f["bank_hash"], base58(&o.footer[1..33]));
    assert_eq!(
        f["producer_time_nanos"],
        u64::from_le_bytes(o.footer[33..41].try_into().unwrap())
    );
    let c = &f["final_cert"];
    assert!(c["notarize"].is_null());
    assert_eq!(c["slot"], cert.slot);
    assert_eq!(c["block_id"], base58(&cert.id));
    assert_eq!(c["finalize"]["signature"], hex(&cert.signature));
    let ranks: Vec<_> = cert
        .selected
        .iter()
        .enumerate()
        .filter_map(|(i, b)| (*b != 0).then_some(i))
        .collect();
    assert_eq!(c["finalize"]["ranks"], json!(ranks));
    let bits = ranks.last().unwrap() + 1;
    let mut bitmap = vec![0; 3 + bits.div_ceil(8)];
    bitmap[1..3].copy_from_slice(&(bits as u16).to_le_bytes());
    for i in ranks {
        bitmap[3 + i / 8] |= 1 << (i % 8);
    }
    assert_eq!(c["finalize"]["bitmap"], hex(&bitmap));
}
