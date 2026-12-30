//! Public setup, independent key derivation, audit and receipt measurements.
use spliff_apps::{
    unsloth_gguf::{self as ud, Scope},
    Result,
};
use spliff_core::{SpliffProof, SrelBundle, TerminalProfile};
use spliff_verify::VerifierKey;
use std::{fs, path::Path, time::Instant};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage="unsloth setup|audit ROOT, check ROOT DIR POSITION LAYER TOKEN... (or routers instead of POSITION LAYER), verify|once|tamper DIR";
    let Some((action, rest)) = args.split_first() else {
        return Err(usage.into());
    };
    if let [root] = rest {
        match action.as_str() {
            "setup" => return ud::setup(Path::new(root)),
            "audit" => return ud::audit(Path::new(root)),
            _ => {}
        }
    }
    let dir = match (action.as_str(), rest) {
        ("check", [_, dir, ..]) => dir,
        ("verify" | "once" | "tamper", [dir]) => dir,
        _ => return Err(usage.into()),
    };
    let read = |name| fs::read(Path::new(dir).join(name));
    let mut statement = read("statement.bin")?;
    let mut proof = read("proof.bin")?;
    let p = SpliffProof::from_bytes(&proof).ok_or("malformed SPLF60")?;
    if p.needs_replay() || p.profile != TerminalProfile::CompactZk {
        return Err("expected standalone compact receipt".into());
    }
    let bytes = read("relation.srel")?;
    let vk = if action == "check" {
        let (scope, request) = match &rest[2..] {
            [r, ids @ ..] if r == "routers" => (Scope::Routers, ids),
            [pos, l, ids @ ..] => (
                Scope::Layer {
                    position: pos.parse()?,
                    layer: l.parse()?,
                },
                ids,
            ),
            _ => return Err(usage.into()),
        };
        let tokens: Vec<u32> = request
            .iter()
            .map(|s| s.parse())
            .collect::<std::result::Result<_, _>>()?;
        let n = scope.schedule_len(tokens.len())?;
        let ids = statement
            .get(..344 * n)
            .ok_or("missing public schedule")?
            .chunks_exact(344)
            .map(|row| row[16..24].try_into().unwrap())
            .collect::<Vec<_>>();
        let vk = ud::verifier(Path::new(&rest[0]), scope, &tokens, &ids)?;
        if vk.srel.encode() != bytes {
            return Err("public key mismatch".into());
        }
        vk
    } else {
        VerifierKey::from_srel(SrelBundle::decode(&bytes).ok_or("invalid relation")?)
    };
    let start = Instant::now();
    if !vk.verify(&statement, &proof) {
        return Err("receipt rejected".into());
    }
    let cold = start.elapsed().as_secs_f64() * 1000.;
    if action == "check" || action == "once" {
        println!("{cold:.3}");
        return Ok(());
    }
    if action == "tamper" {
        if statement.len() <= 56 {
            return Err("missing public schedule".into());
        }
        for i in 0..25 {
            let at = ((proof.len() - 1) as u128 * i / 24) as usize;
            proof[at] ^= 1 << (i % 8);
            assert!(!vk.verify(&statement, &proof));
            proof[at] ^= 1 << (i % 8);
        }
        for at in [0, 16, 56] {
            statement[at] ^= 1;
            assert!(!vk.verify(&statement, &proof));
            statement[at] ^= 1;
        }
        println!("25/25 rejected, wrong token, expert and leaf rejected");
    } else {
        let mut samples = [0.; 3];
        for ms in &mut samples {
            let start = Instant::now();
            assert!(vk.verify(&statement, &proof));
            *ms = start.elapsed().as_secs_f64() * 1000.;
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "cold_ms={cold:.3} median_ms={:.3} samples={samples:?} needs_replay=false",
            samples[1]
        );
    }
    Ok(())
}
