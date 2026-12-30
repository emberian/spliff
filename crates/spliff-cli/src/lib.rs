//! C ABI for accelerators feeding the Rust prover and verifier.
pub use spliff_core::*;
pub use spliff_prover::*;
pub use spliff_verify::{cascade as verify_cascade, relation, sumcheck, terminal, VerifierKey};

pub mod fleet;

/// Parse the execution policy independently of the receipt profile.
pub fn parse_privacy(value: &str) -> spliff_apps::Result<PrivacyMode> {
    match value {
        "structural" => Ok(PrivacyMode::ZkStructuralZeroSkip),
        "constant-time" | "constant" => Ok(PrivacyMode::ZkConstantTime),
        _ => Err("expected --privacy structural|constant-time".into()),
    }
}

/// Extract the optional privacy flag from a benchmark's positional arguments.
pub fn benchmark_args<T: AsRef<std::ffi::OsStr>>(
    mut args: impl Iterator<Item = T>,
) -> spliff_apps::Result<(Vec<T>, PrivacyMode)> {
    let mut positional = Vec::new();
    let mut privacy = None;
    while let Some(arg) = args.next() {
        if arg.as_ref() != "--privacy" {
            positional.push(arg);
            continue;
        }
        if privacy.is_some() {
            return Err("repeated option --privacy".into());
        }
        let value = args.next().ok_or("missing value after --privacy")?;
        privacy = Some(parse_privacy(
            value.as_ref().to_str().ok_or("invalid privacy mode")?,
        )?);
    }
    Ok((positional, privacy.unwrap_or_default()))
}

#[cfg(test)]
#[test]
fn benchmark_privacy_is_opt_in() {
    let parse = |args: &[&'static str]| benchmark_args(args.iter().copied());
    let (args, mode) = parse(&["cpu"]).unwrap();
    assert_eq!(args, ["cpu"]);
    assert_eq!(mode, PrivacyMode::ZkStructuralZeroSkip);
    let (args, mode) = parse(&["cpu", "--privacy", "constant-time", "5"]).unwrap();
    assert_eq!(args, ["cpu", "5"]);
    assert_eq!(mode, PrivacyMode::ZkConstantTime);
    assert!(parse(&["--privacy"]).is_err());
    assert!(parse(&["--privacy", "constant", "--privacy", "structural"]).is_err());
}

#[cfg(all(test, not(target_family = "wasm")))]
mod popcount_tests;
#[cfg(not(target_family = "wasm"))]
mod tpu;
#[cfg(not(target_family = "wasm"))]
pub use tpu::*;
