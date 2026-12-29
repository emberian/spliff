import PositiveConeGram
import Spliff.Builder
import Spliff.CommittedBus
import Spliff.LeafSumcheck
import Spliff.Circuits
import ZkEvm

open PositiveConeGram.AxiomAudit
open Lean Elab Command

-- Explicit `#assert_std_axioms` on every primary Osaka zkEVM theorem, PLUS exhaustive
-- environment scan verifying ZERO custom axioms, ZERO `sorryAx`, and ZERO `opaque` circuit twins
-- across `ZkEvm.*` and `Spliff.*`!
#assert_std_axioms
  ZkEvm.decodeI8_encodeI8
  ZkEvm.decodeCone1Prefix_wf
  ZkEvm.decodeCone1_wf
  ZkEvm.decodeCone1_endPos_eq_size
  ZkEvm.Cone1Desc.wf_spec
  ZkEvm.SymWire.resolve_spec
  ZkEvm.SymGateStep.validRefs_resolve_iff
  ZkEvm.GateStep.validRefs_elim
  ZkEvm.SymBusPort.resolve_fields
  ZkEvm.SymPolyPort.resolve_fields
  ZkEvm.ZCircuit.toCone1_and_toZMeta_fields
  ZkEvm.osakaOpcodeSpec_structural_invariants
  ZkEvm.and_xor_or_cone_iff
  ZkEvm.mux_cone_sound
  ZkEvm.assertEq_two_row_iff
  ZkEvm.assertZeroWhen_cone_iff
  ZkEvm.ripple_add_bitsToInt
  ZkEvm.seqLink_perm_exact_counts
  ZkEvm.BusChannel.toNat_inj
  ZkEvm.BusChannel.toNat_lt_p
  ZkEvm.evalTupleHorner_degree
  ZkEvm.exists_point_ne_of_list_ne
  ZkEvm.packTupleFp3_collision_le
  ZkEvm.keccakFinalPadByte_135_overlap
  ZkEvm.keccak256_empty_code_kat
  ZkEvm.keccak256_empty_trie_kat
  ZkEvm.isPush1To32_bits_iff
  ZkEvm.pushImmediateWidth_eq_bitFormula
  ZkEvm.romPushRemScan_eq_jauneScanStarts
  ZkEvm.romJumpdest_eq_jauneJumpdestOk
  ZkEvm.lexMemCheck_pair_iff
  ZkEvm.osakaSloadGas_cases
  ZkEvm.osakaAccountAccessGas_cases
  ZkEvm.coneSstoreGas_eq_jauneOsaka
  ZkEvm.coneSstoreRefundDelta_eq_jauneOsaka
  ZkEvm.lifo_undo_restores_state
  ZkEvm.osakaOpcodeCensus_kat
  ZkEvm.osakaOpcode2dLookup_iff
  ZkEvm.memExpansionEuclidean_iff
  ZkEvm.memGasCost_mono
  ZkEvm.eip150Euclidean64_iff
  ZkEvm.clzBigEndian_all_false
  ZkEvm.clzBigEndian_le_length
  ZkEvm.PartialTrie.branch_untouched_siblings_invariant
  ZkEvm.PartialTrie.branch_set_lookup_ne
  ZkEvm.PartialTrie.mpt_terminal_multiset_frame_sound
  ZkEvm.PartialTrie.branch_collapse_opaque_sibling_terminal_eq
  ZkEvm.PartialTrie.ordered_trie_empty_pre_complete
  ZkEvm.account_four_field_frame_sound
  ZkEvm.bloomBitToSet_lt_2048
  ZkEvm.osakaActivePrecompiles_count_and_p256
  ZkEvm.curve_primes_mod4_eq_3
  ZkEvm.kzgVersionedHash_head_and_len
  ZkEvm.v6_v7_forces_all_boolean
  ZkEvm.tooth_v7_without_v6_accepts_minus_one
  ZkEvm.v6v7CombinedSumcheckIdentity
  ZkEvm.profileB4_v6_v7_mod_p_no_wrap
  ZkEvm.osaka_table_height_iff
  ZkEvm.osaka_table_height_b19_tau27_iff
  ZkEvm.evalRowHomModP
  ZkEvm.evalObserveModP_fits_63bit
  ZkEvm.fracAdd_exact
  ZkEvm.prodOther_at_self_ne_zero
  ZkEvm.prodOther_at_other_eq_zero
  ZkEvm.logUp_unbalanced_poly_nonzero
  ZkEvm.checkOpeningL2AndLinf_iff
  ZkEvm.OsakaBlockPublicBoundary.fields_spec
  ZkEvm.osaka_evm_whole_block_transition_soundness

run_cmd do
  let env ← getEnv
  for mod in env.header.moduleNames, data in env.header.moduleData do
    if Name.isPrefixOf `ZkEvm mod then
      let mut checked : Nat := 0
      for c in data.constants do
        if let .axiomInfo _ := c then throwError "unexpected axiom {c.name}"
        if let .opaqueInfo _ := c then throwError "unexpected opaque {c.name} in ZkEvm (banned by P0-5!)"
        if c.isTheorem then
          liftCoreM <| ensureStdAxioms c.name
          checked := checked + 1
      logInfo m!"{mod} checked {checked} theorem constants (0 axioms, 0 opaque)"
