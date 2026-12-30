#![cfg_attr(not(feature = "std"), no_std)]
//! Core algebra, `.srel` relation IR, Fiat-Shamir transcript, Rice/CDT codec,
//! and SPLF60 receipt encoding.
//!
//! Disable default features for `no_std` with `alloc`. Wasm SIMD kernels
//! are selected when the target enables `simd128`.

extern crate alloc;

pub mod b4;
pub mod codec;
pub mod field;
pub mod q100;
pub mod srel;
pub mod transcript;
pub mod wire;

pub use codec::{rice_pack, rice_unpack, TerminalProfile};
pub use field::{
    b4_rank_for_k, invert_quinary_unit, lt_prefix_mle, transform_ring60, B4Ring, Ring60,
    Slot8, B4_N, B4_P1, B4_P2, B4_RANK, E4, P60, PM60_D, PM60_RANK, PM60_SLOTS, ZETA16,
};
pub use srel::{
    BitSliceOp, HotwireLinkSpec, OneHotChunkSpec, PrivacyMode, RowEvaluator, ShoutRomSpec,
    SrelBundle, TableSpec, TwistMemSpec, VirtualOperandSpec, SREL_MAGIC,
};
pub use transcript::Transcript;
pub use wire::{SpliffProof, TableFoldSummary, PROOF_MAGIC};
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;
