import PositiveConeGram
import Spliff.Builder
import Spliff.CommittedBus
import SolanaSlot.EvalRowsAndLogUp
import SolanaSlot.Cones
import SolanaSlot.BuilderSound
import SolanaSlot.RomAndFrameCones
import SolanaSlot.FinalityAndProfiles

open PositiveConeGram.AxiomAudit
open Lean Elab Command

#assert_std_axioms
  SolanaSlot.int_sq_sub_nonneg
  SolanaSlot.int_sq_sub_eq_zero_iff
  SolanaSlot.sumR_nonneg
  SolanaSlot.sumR_eq_zero_of_nonneg
  SolanaSlot.v6_and_v7_force_boolean
  SolanaSlot.v7_without_v6_unsound_tooth
  SolanaSlot.expand_mleFp3
  SolanaSlot.weight_sum_one
  SolanaSlot.mle_const
  SolanaSlot.mle_sub
  SolanaSlot.combined_v6_v7_sumcheck_sound
  SolanaSlot.v6_linear_separation_over_gamma
  SolanaSlot.ip_fold
  SolanaSlot.mod_sum
  SolanaSlot.bump_sum
  SolanaSlot.EvalLayer.hom
  SolanaSlot.EvalLayer.fork_extract
  SolanaSlot.logUpStep_eval
  SolanaSlot.logUpReduce_den_eq_product
  SolanaSlot.logUpReduce_zero_sound
  SolanaSlot.EvalLayer.fork_extract_cleared
  SolanaSlot.Cones.codeInvariant_band
  SolanaSlot.Cones.codeInvariant_bandXor
  SolanaSlot.Cones.codeInvariant_publicPinBit
  SolanaSlot.Cones.packedCone_sound_over_Z
  SolanaSlot.Cones.gate_sound_over_Z
  SolanaSlot.Cones.fastThreshold_spec
  SolanaSlot.Cones.accepted_payer_exact
  SolanaSlot.Cones.feeRollback_blocks_wraparound_mint
  SolanaSlot.Cones.bls384_noncanonical_multiple_rejected
  SolanaSlot.Cones.aluCone_wf
  SolanaSlot.Cones.shiftCone_wf
  SolanaSlot.Cones.feeCone_wf
  SolanaSlot.Cones.blake3GCone_wf
  SolanaSlot.Cones.ltDeltaCone_wf
  SolanaSlot.Cones.stepMemCone_wf
  SolanaSlot.Cones.mulDivLimbCone_wf
  SolanaSlot.Cones.edLimbCone_wf
  SolanaSlot.Cones.edCanonCone_wf
  SolanaSlot.Cones.blsCanonCone_wf
  SolanaSlot.Cones.votorCone_wf
  SolanaSlot.RomAndFrameCones.romDecodeCone_wf
  SolanaSlot.RomAndFrameCones.memPrivCone_wf
  SolanaSlot.RomAndFrameCones.memPriv_blocks_cpi_escalation_and_rodata_write
  SolanaSlot.RomAndFrameCones.shredMerkleCone_wf
  SolanaSlot.DynamicFecLayout.boundaryIndices_strict_mono
  SolanaSlot.DynamicFecLayout.mainnet_482653434_and_482658242_indices
  SolanaSlot.maskedStakeSum_le_stakeSum
  SolanaSlot.inclusion_exclusion_stake
  SolanaSlot.votor_fast_quorum_intersection
  SolanaSlot.votor_fast_slow_quorum_intersection
  SolanaSlot.radii_shared_block_65536
  SolanaSlot.certified_shared_block_k256_kappa7_tau18
  SolanaSlot.certified_slot_m20_k256_kappa7_tau18
  SolanaSlot.certified_slot_m18_k256_kappa7_tau18
  SolanaSlot.SolanaSlotPublicBoundary.fields_spec
  SolanaSlot.SolanaSbpfStepWitness.fields_spec
  SolanaSlot.SolanaTxFeeWitness.fields_spec
  SolanaSlot.SolanaAccountScanRow.fields_spec
  SolanaSlot.solana_slot_whole_transition_and_finality_soundness

run_cmd do
  let env ← getEnv
  for mod in env.header.moduleNames, data in env.header.moduleData do
    if Name.isPrefixOf `SolanaSlot mod then
      let mut checked : Nat := 0
      for c in data.constants do
        if let .axiomInfo _ := c then throwError "unexpected axiom {c.name}"
        if let .opaqueInfo _ := c then throwError "unexpected opaque {c.name}"
        if c.isTheorem then
          liftCoreM <| ensureStdAxioms c.name
          checked := checked + 1
      logInfo m!"{mod} checked {checked} theorem constants"
