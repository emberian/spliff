//! A checkpoint is checked against the statement an independent scan
//! of the block receipts produced. It cannot authenticate that scan alone.
use spliff_verify::{TerminalProfile, VerifierKey};

pub const FRAME_BYTES: usize = 36 * 1024;

pub fn check_frame(vk: &VerifierKey, expected: &[u8], frame: &[u8]) -> bool {
    let Some(tail) = frame.strip_prefix(expected) else {
        return false;
    };
    let Some((len, body)) = tail.split_first_chunk::<4>() else {
        return false;
    };
    let Some((proof, padding)) = body.split_at_checked(u32::from_le_bytes(*len) as usize) else {
        return false;
    };
    frame.len() == FRAME_BYTES
        && padding.iter().all(|x| *x == 0)
        && vk.verify_pair(expected, proof, TerminalProfile::CompactZk, None)
}
