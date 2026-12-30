//! C ABI for accelerators feeding the Rust prover and verifier.
pub use spliff_core::*;
pub use spliff_prover::*;
pub use spliff_verify::{cascade as verify_cascade, relation, sumcheck, terminal, VerifierKey};

pub mod fleet;

#[cfg(all(test, not(target_family = "wasm")))]
mod popcount_tests;
#[cfg(not(target_family = "wasm"))]
mod tpu;
#[cfg(not(target_family = "wasm"))]
pub use tpu::*;
