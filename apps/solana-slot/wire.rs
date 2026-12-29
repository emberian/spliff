//! Signed ledger inclusion and a private opening of slot rows.
//! The certificate targets are explicitly distinct from slot execution.
pub const HEADER: usize = 193;
// Hard parser bound for v7. The proof size target is reported separately.
pub const MAX: usize = 250_000;
pub const PROFILE: usize = 36;
pub fn valid_size(opening: &[u8], total: usize) -> bool {
    match opening.get(PROFILE) {
        Some(2) => total <= MAX,
        Some(5) => total <= 210_000,
        _ => false,
    }
}
pub const MAGIC: &[u8; 8] = b"SLDGR\x07\0\0";
pub use crate::epoch::REGISTRY;
pub fn leader(slot: u64) -> Option<ed25519_dalek::VerifyingKey> {
    let s = match slot {
        482653434 | 482653435 => "5EhGYUyQNrxgUbuYF4vbL2SZDT6RMfhq3yjeyevvULeC",
        482658242 | 482658243 => "E1r4Psq84tHfQ6aPTvvDka4U3u8zPVD7gEUrH25RdxHL",
        _ => return None,
    };
    ed25519_dalek::VerifyingKey::from_bytes(&bs58::decode(s).into_vec().ok()?.try_into().ok()?).ok()
}
pub fn binding(header: &[u8], body: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("solcap/ledger/inclusion/v7");
    h.update(header);
    h.update(&(body.len() as u64).to_le_bytes());
    h.update(body);
    *h.finalize().as_bytes()
}

// Borrow only the signed roots and the first packet's chain field.
// The marker verifier authenticates both independently of the row proof.
#[derive(Clone, Copy)]
pub struct Shreds<'a> {
    pub slot: u64,
    pub parent: u64,
    roots: &'a [u8],
    chain: [u8; 32],
    poh_end: [u8; 32],
}
impl<'a> Shreds<'a> {
    pub fn new(header: &[u8], ledger: &'a [u8]) -> Option<Self> {
        let slot = u64::from_le_bytes(header.get(..8)?.try_into().ok()?);
        let parent = u64::from_le_bytes(header.get(8..16)?.try_into().ok()?);
        let sets = u16::from_le_bytes(ledger.get(..2)?.try_into().ok()?) as usize;
        if !matches!((slot, sets), (482653434, 24) | (482658242, 28)) {
            return None;
        }
        let roots = ledger.get(2..2 + 96 * sets)?;
        let first = ledger.get(2 + roots.len()..)?;
        let used = packet_bytes(first)?;
        let chain = first.get(used..used + 32)?.try_into().ok()?;
        Some(Self {
            slot,
            parent,
            roots,
            chain,
            poh_end: header.get(112..144)?.try_into().ok()?,
        })
    }
}

// The packet excludes the 64-byte signature, which is shared by the set.
// Unused payload bytes are defined to be zero and consume no wire bytes.
pub fn packet_bytes(packet: &[u8]) -> Option<usize> {
    let end = u16::from_le_bytes(packet.get(22..24)?.try_into().ok()?) as usize;
    (88..=1051).contains(&end).then(|| end - 64)
}

#[repr(C)]
struct Descriptor {
    data: *const u8,
    len: usize,
}
impl Descriptor {
    fn new(bytes: &'static [u8]) -> Self {
        Self {
            data: bytes.as_ptr(),
            len: bytes.len(),
        }
    }
}

// All pointed-to arrays are borrowed for one synchronous native call.
#[repr(C)]
pub struct Claim {
    pub binding: [u8; 32],
    pub count: u64,
    pub cu: u64,
    pub sigs: u64,
    pub pre: *const u8,
    pub post: *const u8,
    pub fee_cone: *const u8,
    pub fee_len: usize,
    sha: Descriptor,
    swap: Descriptor,
    ed: Descriptor,
    blake: Descriptor,
    slot: u64,
    parent: u64,
    roots: *const u8,
    pub first_chain: [u8; 32],
    pub poh_start: [u8; 32],
    pub poh_end: [u8; 32],
}

impl Claim {
    pub fn new(
        shreds: Shreds<'_>,
        binding: [u8; 32],
        count: u64,
        cu: u64,
        sigs: u64,
        pre: &[u8],
        post: &[u8],
    ) -> Self {
        let fee = include_bytes!("cones/fee_rollback.cone");
        assert_eq!((pre.len(), post.len()), (2048, 2048));
        Self {
            binding,
            count,
            cu,
            sigs,
            pre: pre.as_ptr(),
            post: post.as_ptr(),
            fee_cone: fee.as_ptr(),
            fee_len: fee.len(),
            sha: Descriptor::new(include_bytes!("cones/sha256.cone")),
            swap: Descriptor::new(include_bytes!("cones/shred_merkle_step.cone")),
            ed: Descriptor::new(include_bytes!("cones/ed25519_canon255.cone")),
            blake: Descriptor::new(include_bytes!("cones/blake3_g.cone")),
            slot: shreds.slot,
            parent: shreds.parent,
            roots: shreds.roots.as_ptr(),
            first_chain: shreds.chain,
            // Parent blockhash queue tips from the two capture contexts.
            poh_start: hex::decode(match shreds.slot {
                482653434 => "6c3207579f7c9849ef340dbe3899054ed42b9ee71823ab0d6c10a827f09ad12c",
                482658242 => "dffa0c91c66a0a450b725d5a12f207ca93011233e37a45b9f7d8fe15204742bf",
                _ => unreachable!(),
            })
            .unwrap()
            .try_into()
            .unwrap(),
            poh_end: shreds.poh_end,
        }
    }
}
