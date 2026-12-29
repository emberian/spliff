// Shared by the build-time registry compiler and both slot binaries.
pub const REGISTRY: &str = "3e69b061c009ecca9988212b34c1587953d9ac3e8085de17591612df971b2312";
pub const EPOCH: u64 = 1117;
pub const VERSION: u16 = 50093;
pub const VOTERS: usize = 644;
pub const SLOTS: u64 = 432000;
pub const DST: &[u8] = b"BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_POP_";

pub fn vote(slot: u64, id: &[u8; 32], version: u16) -> [u8; 43] {
    let mut m = [0; 43];
    m[0] = 1;
    m[1..9].copy_from_slice(&slot.to_le_bytes());
    m[9..41].copy_from_slice(id);
    m[41..].copy_from_slice(&version.to_le_bytes());
    m
}

pub fn fast_quorum(stake: u64, total: u64) -> bool {
    total != 0 && 5 * u128::from(stake) >= 4 * u128::from(total)
}
