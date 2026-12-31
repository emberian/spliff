use super::*;
use solana_slot::{capture_verifier, certificate_target, CaptureExpectation};

pub(super) fn digest(value: &str) -> Result<[u8; 32]> {
    Ok(*blake3::Hash::from_hex(value)?.as_bytes())
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let slot = args.next().ok_or(HELP)?.parse()?;
    let target = certificate_target(slot)?;
    let relation = args.next().ok_or(HELP)?;
    let statement = args.next().ok_or(HELP)?;
    let receipt = args.next().ok_or(HELP)?;
    let (mut pre, mut key, mut input, mut trace, mut profile) = (None, None, None, None, None);
    let mut finality = false;
    while let Some(k) = args.next() {
        let mut value = || option_value(&mut args, &k);
        match k.as_str() {
            "--pre-lattice-digest" if pre.is_none() => pre = Some(digest(&value()?)?),
            "--vk-digest" if key.is_none() => key = Some(digest(&value()?)?),
            "--input" if input.is_none() => input = Some(PathBuf::from(value()?)),
            "--full-trace" if trace.is_none() => trace = Some(PathBuf::from(value()?)),
            "--profile" if profile.is_none() => profile = Some(parse_verify_profile(&value()?)?),
            "--require-finality" if !finality => finality = true,
            _ => return Err(format!("unknown or duplicate verification option {k}").into()),
        }
    }
    if finality && slot != target {
        return Err(format!("certificate for {target} does not finalize {slot}").into());
    }
    let pre_lattice_digest = pre.ok_or("supply a trusted --pre-lattice-digest HEX")?;
    let vk_digest = match (key, input) {
        (Some(vk), None) if trace.is_none() => vk,
        (None, Some(root)) => {
            let w = solana_slot::capture_with_trace(&root, slot, trace.as_deref())?;
            w.srel.vk_digest()
        }
        _ => {
            return Err(
                "supply a trusted --vk-digest HEX or --input SOLCAP_DIR [--full-trace FILE]".into(),
            )
        }
    };
    // Reject an untrusted key before allocating the decoded relation.
    let bytes = fs::read(relation)?;
    if blake3::hash(&bytes).as_bytes() != &vk_digest {
        return Err("unexpected Solana verification key".into());
    }
    let srel = spliff_core::SrelBundle::decode(&bytes).ok_or("invalid .srel")?;
    drop(bytes);
    let statement = fs::read(statement)?;
    let expected = CaptureExpectation {
        slot,
        pre_lattice_digest,
        vk_digest,
    };
    let vk = capture_verifier(srel, &statement, expected)?;
    verify(&vk, &statement, &fs::read(receipt)?, None, profile)?;
    report(slot, target);
    Ok(())
}

pub(super) fn report(slot: u64, target: u64) {
    let scope = if slot == target {
        "successor"
    } else {
        "in-footer"
    };
    println!(
        "  slot={slot} certificate_target={target} certificate={scope} same_slot_finality={}",
        slot == target
    );
    println!("  One single-frame guest checks a selected net change with signer privileges assumed.");
}

#[cfg(test)]
mod tests {
    #[test]
    fn solana_verification_requires_independent_inputs() {
        let check = |slot: &str, options: &[&str]| {
            let mut args = vec!["solana", "verify", slot, "relation", "statement", "receipt"];
            args.extend_from_slice(options);
            super::super::run(args.into_iter().map(str::to_owned))
                .unwrap_err()
                .to_string()
        };
        assert!(check("482658242", &[]).contains("--pre-lattice-digest"));
        assert!(
            check("482658242", &["--pre-lattice-digest", &"00".repeat(32)]).contains("--vk-digest")
        );
        assert!(check("482653434", &["--require-finality"]).contains("does not finalize"));
        assert!(check("482658243", &[]).contains("unsupported slot"));
    }
}
