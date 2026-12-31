//! Application policy for an independently authenticated capture key.
use super::*;
use spliff_core::srel::{Port, WireLink::{Copy, Pin}};

/// Both digests must come from the verifier's own state or trusted capture.
/// The key fixes the guest path, journal identities and epoch assumptions.
/// The pre-lattice digest is a separate public input, absent from the key.
#[derive(Clone, Copy)]
pub struct CaptureExpectation {
    pub slot: u64,
    pub pre_lattice_digest: [u8; 32],
    pub vk_digest: [u8; 32],
}

/// Only 482658242 has a successor certificate for its own block id.
/// The in-footer certificate for 482653432 does not finalize 482653434.
pub fn certificate_target(slot: u64) -> Result<u64> {
    match slot {
        482658242 => Ok(slot),
        482653434 => Ok(482653432),
        _ => Err("unsupported slot".into()),
    }
}

/// Authenticate the exact relation and check its public claim. Verify the
/// receipt against this same statement using the returned key. A caller
/// requiring same-slot finality must also require certificate_target(slot)
/// to equal slot. The earlier target authenticates a separate block.
pub fn capture_verifier(
    srel: SrelBundle,
    statement: &[u8],
    expected: CaptureExpectation,
) -> Result<spliff_verify::VerifierKey> {
    let digest = *blake3::hash(&srel.try_encode().ok_or("invalid capture key")?).as_bytes();
    if digest != expected.vk_digest {
        return Err("unexpected Solana verification key".into());
    }
    check_capture(&srel, statement, expected.slot, expected.pre_lattice_digest)?;
    Ok(spliff_verify::VerifierKey::from_srel_with_digest(srel, digest))
}

pub(super) fn check_capture(s: &SrelBundle, statement: &[u8], slot: u64, pre: Digest) -> Result<()> {
    let target = certificate_target(slot)?;
    if s.name != format!("solana/{slot}/certificate/{target}") {
        return Err("unexpected capture slot or certificate target".into());
    }
    let size = s.tables.len().checked_mul(8).ok_or("too many tables")?;
    let end = statement.len().checked_sub(size).ok_or("truncated capture statement")?;
    let (prefix, mut counts) = statement.split_at(end);
    let mut rows = Vec::with_capacity(s.tables.len());
    let mut offsets = Vec::with_capacity(s.tables.len());
    let mut bits = 0usize;
    for t in &s.tables {
        let n = usize::try_from(num(&mut counts)?)?;
        if n == 0 {
            return Err("empty capture table".into());
        }
        rows.push(n);
        offsets.push(bits);
        bits = n.checked_mul(t.public_ties as usize)
            .and_then(|width| bits.checked_add(width)).ok_or("capture bit offset overflow")?;
    }
    // check_app_statement also checks the receipt counts when the proof
    // is verified. Validate key-side extents before reading any public bit.
    s.check_row_counts(&rows).ok_or("capture row counts disagree with wiring")?;
    let (public, trailer) = prefix.split_at_checked(bits.div_ceil(8)).ok_or("short public rows")?;
    if (bits % 8 != 0 && public[bits / 8] >> (bits % 8) != 0)
        || trailer != Witness::new(&s.name, blake3::hash(REGISTRY).as_bytes()).statement
    {
        return Err("invalid capture framing or registry".into());
    }
    let singleton = |name: &str, width: u32| -> Result<(u16, usize)> {
        let mut ids = s.tables.iter().enumerate().filter(|(_, t)| t.name == name);
        let (i, t) = ids.next().ok_or_else(|| format!("missing {name}"))?;
        if ids.next().is_some() || t.public_ties != width || rows[i] != 1 {
            return Err(format!("invalid {name} layout").into());
        }
        Ok((u16::try_from(i)?, offsets[i]))
    };
    let (pre_id, start) = singleton("bank_pre_lattice", 256)?;
    let (head, bank) = singleton("sbpf_bank_hash", 832)?;
    let (block, header) = singleton("solana_block", 640)?;
    let (cert, vote) = singleton("votor_certificate", 1496)?;
    singleton("sbpf_exit", 64)?;
    singleton("votor_quorum", 644)?;
    let links = &s.hotwire.as_ref().ok_or("missing capture wiring")?.bindings;
    let signed_slot = Port(cert, 0, 10);
    if !links.contains(&Copy(Port(head, 0, 578), Port(block, 0, 66), 256))
        || !links.contains(&Copy(signed_slot, Port(block, 0, 578), 64))
    {
        return Err("missing bank or certificate link".into());
    }
    if !links.iter().any(|&link| matches!(link,
        Copy(Port(t, 32, 2), Port(dst, 0, 258), 256)
        if dst == pre_id && s.tables.get(t as usize).is_some_and(|spec| spec.name == "sha256-weighted")
    )) {
        return Err("missing starting lattice SHA link".into());
    }
    // The quorum bitmap leaves all subsequent public rows unaligned.
    let byte = |pos: usize| -> u8 {
        let (index, shift) = (pos / 8, pos % 8);
        let word = u16::from_le_bytes([public[index], public.get(index + 1).copied().unwrap_or(0)]);
        (word >> shift) as u8
    };
    let word = |base: usize| u64::from_le_bytes(std::array::from_fn(|i| byte(base + 8 * i)));
    let digest = |base: usize| -> Digest { std::array::from_fn(|i| byte(base + 8 * i)) };
    if digest(start) != pre {
        return Err("starting lattice digest mismatch".into());
    }
    if word(header) != slot || word(header + 576) != target || word(vote + 8) != target
        || byte(vote) != 1 || digest(bank + 576) != digest(header + 64)
    {
        return Err("inconsistent slot, vote or bank hash".into());
    }
    if target == slot {
        if !links.contains(&Copy(signed_slot, Port(block, 0, 2), 64))
            || !links.contains(&Copy(Port(cert, 0, 74), Port(block, 0, 322), 256))
            || digest(vote + 72) != digest(header + 320)
        {
            return Err("successor certificate does not finalize this block".into());
        }
    } else if !links.contains(&Pin(signed_slot, 64, target)) {
        return Err("missing in-footer certificate target".into());
    }
    Ok(())
}
