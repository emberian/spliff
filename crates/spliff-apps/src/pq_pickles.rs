//! Host-side PM60 response folding and native receipt scans.
//! Payment reachability is exposed through [`crate::payment_accumulator`].
use super::*;
use spliff_core::{PrivacyMode, TerminalProfile};
use spliff_prover::{try_prove_pair, FusedTableEngine};
use spliff_verify::{terminal::OpeningSummary, VerifierKey};

pub mod fold;
pub mod osaka;
pub mod payment_accumulator;
mod wire;

use fold::PrivateOpening;
pub use fold::{ResetNorm, RESET_INF};
#[cfg(test)]
use payment_accumulator::State;
use payment_accumulator::{StepCircuit, WIDTH};
use wire::{Digest, NONE};
