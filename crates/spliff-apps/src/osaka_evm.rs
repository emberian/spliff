//! Offline ethcap-1 replay and historical boundary pins. This module
//! exposes no proof relation. The replay checks execution in REVM.
use super::*;
use std::{fs, path::Path, sync::OnceLock};

const TEMPLATES: [&str; 19] = [
    "block_anchor",
    "opcode_lut",
    "keccak_round8",
    "keccak_sponge",
    "bytecode_rom",
    "call_frame",
    "stack_rw",
    "rw_table",
    "mem_window_stream",
    "opcode_step",
    "alu256",
    "mul256_poly",
    "secp_mod_poly",
    "mpt_node",
    "account_leaf",
    "tx_receipt_bloom",
    "sha256_block",
    "secp256k1_recover",
    "bls_mul384_kzg",
];
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fixture {
    pub number: u64,
    pub gas: u64,
    /// Pre-state root, current block hash and post-state root.
    pub roots: [[u8; 32]; 3],
    /// Configuration, parent block hash and current block hash.
    pub statement: [u8; 96],
}

impl Fixture {
    pub fn parent_hash(&self) -> &[u8] {
        &self.statement[32..64]
    }

    pub fn check_successor(&self, next: &Self) -> Result<()> {
        if next.parent_hash() != self.roots[1] {
            return Err(format!(
                "block {} has a different parent than {}",
                next.number, self.number
            )
            .into());
        }
        if next.roots[0] != self.roots[2] {
            return Err(format!("state root discontinuity at {}", next.number).into());
        }
        if self.number.checked_add(1) != Some(next.number) {
            return Err("nonconsecutive block heights".into());
        }
        Ok(())
    }
}

/// Historical pins are available offline. Other blocks require an actual recording.
pub fn fixture(number: u64) -> Result<Fixture> {
    if let Some(pin) = pinned(number)? {
        return Ok(pin);
    }
    let dir = std::env::var_os("ETHCAP_DIR")
        .or_else(|| std::env::var_os("CAPTURES"))
        .ok_or("supply ETHCAP_DIR or call capture with a recording path")?;
    capture(number, Path::new(&dir))
}

fn pinned(number: u64) -> Result<Option<Fixture>> {
    // The root and configuration pins travel with the verifier fixture.
    // A deployed binary has no dependency on its build directory.
    let (text, bytes) = match number {
        26651203 => (
            include_str!("../../../apps/evm-block/inputs/26651203"),
            include_bytes!("../../../apps/evm-block/proofs/26651203.pub"),
        ),
        26652316 => (
            include_str!("../../../apps/evm-block/inputs/26652316"),
            include_bytes!("../../../apps/evm-block/proofs/26652316.pub"),
        ),
        _ => return Ok(None),
    };
    templates()?;
    let mut fields = text.split_whitespace();
    let mut roots = [[0; 32]; 3];
    for root in &mut roots {
        let hex = fields
            .next()
            .and_then(|s| s.strip_prefix("0x"))
            .filter(|s| s.len() == 64 && s.is_ascii())
            .ok_or("invalid block root")?;
        for (i, b) in root.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)?;
        }
    }
    let gas = fields.next().ok_or("missing gas")?.parse()?;
    let mut statement = [0; 96];
    if fields.next().is_some()
        || bytes.len() != 96
        || bytes[..32] != *blake3::Hash::from_hex(FIXTURE_CONFIG)?.as_bytes()
        || bytes[64..] != roots[1]
    {
        return Err("block fixture mismatch".into());
    }
    statement.copy_from_slice(bytes);
    Ok(Some(Fixture {
        number,
        gas,
        roots,
        statement,
    }))
}

// These captures carry the original configuration ID in their public
// statement. Pin it together with its compiled template VK. This keeps
// previously recorded public bytes stable when loading the v0.3 relation.
const FIXTURE_CONFIG: &str = "3b0e4809384653b3eeda1cfa8f7d4bc42a2c92a3936bceecaf8a1002138ff65d";
const TEMPLATE_VK: &str = "4465c76493c675c6af825074befeb558cc609dbc5c08451adcdf9bd3ffede80b";

fn templates() -> Result<&'static SrelBundle> {
    static BUNDLE: OnceLock<std::result::Result<SrelBundle, &'static str>> = OnceLock::new();
    match BUNDLE.get_or_init(|| {
        let raw = include_bytes!("../../../srel/osaka_evm.srel");
        if blake3::hash(raw).to_hex().as_str() != TEMPLATE_VK {
            return Err("Osaka template VK differs from the recorded configuration");
        }
        let s = SrelBundle::decode(raw).ok_or("invalid Osaka SREL")?;
        if s.name != "osaka_evm" || !s.tables.iter().map(|t| t.name.as_str()).eq(TEMPLATES) {
            return Err("wrong Osaka templates");
        }
        Ok(s)
    }) {
        Ok(s) => Ok(s),
        Err(msg) => Err((*msg).into()),
    }
}

mod replay;
mod trie;
use revm::primitives::{keccak256, Address, B256, U256};
use serde_json::Value;
fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(|| "expected a string".into())
}

/// Replay a mainnet directory or its numbered ethcap-1 child, even if
/// a historical pin is available. The returned boundary is host-checked.
pub fn capture(number: u64, dir: &Path) -> Result<Fixture> {
    replay::run(number, dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn historical_boundaries() -> Result<()> {
        for n in [26651203, 26652316] {
            let f = fixture(n)?;
            assert_eq!(f.number, n);
            assert_eq!(f.statement[64..], f.roots[1]);
            assert!(f.check_successor(&f).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs ethcap-1 recordings"]
    fn consecutive_mainnet() -> Result<()> {
        let dir = std::env::var_os("CAPTURES").ok_or("supply CAPTURES")?;
        let mut previous: Option<Fixture> = None;
        for n in 26664656..=26664665 {
            let f = capture(n, Path::new(&dir))?;
            if let Some(prev) = previous {
                prev.check_successor(&f)?;
                let mut broken = f.clone();
                broken.roots[0][0] ^= 1;
                assert!(prev.check_successor(&broken).is_err());
            }
            previous = Some(f);
        }
        Ok(())
    }
}
