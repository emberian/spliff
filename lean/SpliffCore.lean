import PositiveConeGram
import Spliff.Circuits
import Spliff.Blake3
import Spliff.Rv64
import Spliff.LeafSumcheck
import Spliff.CommittedBus
import Spliff.SuccinctSplitFold
import Spliff.ZeroKnowledge
import Spliff.SystemTheorems
import Spliff.HeterogeneousDag
import Spliff.OuterCascade
import Spliff.PaperProofs
import Spliff.CompletenessProofs
import Spliff.AdaptiveQrom
import Spliff.InteractiveRewinding

open PositiveConeGram.AxiomAudit
open Lean Elab Command

-- Hand-named declarations plus an exhaustive check for generated proofs.
#assert_std_axioms
  PositiveConeGram.TopLevel.eval_sum7LinExpr
  PositiveConeGram.TopLevel.wireSoundFor_weaken_skipAdder7
  PositiveConeGram.TopLevel.wireSoundFor_skipAdder7LowCarryWire
  PositiveConeGram.TopLevel.wireSoundFor_skipAdder7HighCarryWire
  PositiveConeGram.TopLevel.wireSoundFor_skipAdder7VirtualUnitWire
  Spliff.Collision.msis
  Spliff.small_sq
  Spliff.ip_difference
  Spliff.opening_unique_or_msis
  Spliff.recombine
  Spliff.decomp_at
  Spliff.roots_bind
  Spliff.allBelow_iff
  Spliff.checkRoot_iff
  Spliff.digit_small
  Spliff.wide_small
  Spliff.wide_injective
  Spliff.wide_bind
  Spliff.Circuits.cached_wire
  Spliff.Circuits.sha256ConeDag_wf
  Spliff.Circuits.simon128ConeDag_wf
  Spliff.Circuits.output_agrees
  Spliff.Circuits.sha256_witness
  Spliff.Circuits.simon128_witness
  Spliff.Circuits.abc_reference
  Spliff.Circuits.kat_iff
  Spliff.Circuits.sha256_kat_agreement
  Spliff.Circuits.simon128_kat_agreement
  Spliff.Bus.product_degree
  Spliff.Bus.product_perm
  Spliff.Bus.root_mem
  Spliff.Bus.product_determines
  Spliff.Bus.product_error
  Spliff.Bus.pin_iff
  Spliff.Bus.limb_value
  Spliff.Bus.mul_sound
  Spliff.Bus.limb_box
  Spliff.Bus.honestMul_ok
  Spliff.Bus.cast_value
  Spliff.Bus.raw_correct
  Spliff.Bus.row_sound
  Spliff.Bus.run_sound
  Spliff.Bus.makeRow_ok
  Spliff.Bus.generate_ok
  Spliff.Bus.coord_inj
  Spliff.Bus.payload_inj
  Spliff.Bus.bus_sound
  Spliff.Bus.committedBus_sound
  Spliff.Bus.bitAt_bool
  Spliff.Bus.decode_bits
  Spliff.Bus.decode_scale
  Spliff.Bus.decode_congr
  Spliff.Bus.decode_products
  Spliff.Bus.limbCone_iff
  Spliff.Bus.carryCone_iff
  Spliff.Bus.rowCone_iff
  Spliff.Bus.rowCone_sound
  Spliff.Bus.rowCone_complete
  Spliff.Bus.bus_complete
  Spliff.Bus.Chain.step_inv
  Spliff.Bus.chain_iff
  Spliff.Bus.relation_iff
  Spliff.Bus.private_bus_bound
  Spliff.cube_zero
  Spliff.no_ratio
  Spliff.Fp3.mul_def
  Spliff.Fp3.add_def
  Spliff.Fp3.neg_def
  Spliff.Fp3.zero_def
  Spliff.Fp3.one_def
  Spliff.Fp3.cubic_relation
  Spliff.Fp3.adj_mul
  Spliff.Fp3.norm_nonzero
  Spliff.Fp3.inv_spec
  Spliff.Fp3.div_spec
  Spliff.prime_p
  Spliff.fp_cast_zero
  Spliff.round_sum
  Spliff.degree_round
  Spliff.Quad.degree
  Spliff.sum_cap
  Spliff.tuples_size
  Spliff.accept_cap
  Spliff.quadSumcheck_sound_count_le
  Spliff.quadSumcheck_sound_frac
  Spliff.Leaf.cast_residue
  Spliff.Leaf.mod_p_lift
  Spliff.Leaf.expand_mle
  Spliff.Leaf.component_pack
  Spliff.Leaf.pack_add
  Spliff.Leaf.pack_scale
  Spliff.Leaf.total_linear
  Spliff.Leaf.mix_ip
  Spliff.Leaf.Instance.target_eq_quadForm
  Spliff.Leaf.Instance.terminal
  Spliff.Leaf.Instance.ip_swap
  Spliff.Leaf.Instance.contraction_identity
  Spliff.Leaf.Instance.inner_int
  Spliff.Leaf.Instance.contracted_sound
  Spliff.Leaf.Instance.leaf_closure
  Spliff.honest_eval
  Spliff.honest_complete
  Spliff.post_challenge_counterexample
  Spliff.Leaf.Instance.terminal_from_blocks
  Spliff.degree_const
  Spliff.degree_sub
  Spliff.degree_scale
  Spliff.degree_linear
  Spliff.roots_le
  Spliff.squarePow_spec
  Spliff.modPow_spec
  Spliff.noncube_certificate
  Spliff.generator_certificate
  Spliff.has_factor
  Spliff.fp_pow_mul
  Spliff.power_multiple
  Spliff.gen_period
  Spliff.gen_min
  Spliff.coverAux
  Spliff.fermat
  Spliff.invFp_spec
  Spliff.no_cube
  Spliff.Split.unflatten
  Spliff.Split.rejoin
  Spliff.Split.sum_abs
  Spliff.Split.short_fold
  Spliff.Split.block_index
  Spliff.Split.short_reshape
  Spliff.Split.short_join
  Spliff.Split.sum_more
  Spliff.Split.split_sum
  Spliff.Split.split_functional
  Spliff.Split.ip_fold
  Spliff.Split.mod_sum
  Spliff.Split.Layer.hom
  Spliff.Split.Layer.link_iff
  Spliff.Split.Layer.alpha_iff
  Spliff.Split.Layer.short_iff
  Spliff.Split.Layer.unique_or_msis
  Spliff.Split.roots_complete
  Spliff.Split.preJ_independent
  Spliff.Split.Plan.shadow_eq
  Spliff.Split.Plan.shadow_honest
  Spliff.Split.Plan.core_iff
  Spliff.Split.Plan.complete_core
  Spliff.Split.Plan.complete
  Spliff.Split.fork_diff_sum
  Spliff.Split.general_fork_difference_relations
  Spliff.Split.fork_extract_cleared
  Spliff.Split.Plan.GeneralFork.open_mid
  Spliff.Split.Plan.extract_two_hops_general
  Spliff.Split.Plan.extract_two_hops_or_bad_bin1
  Spliff.Split.layer_bin1_denom_reset
  Spliff.Split.sharedBlock_hop2_extract_or_bad_bin1
  Spliff.Split.shared_block_bin1_union_bound
  Spliff.Split.kronecker_block_functional
  Spliff.Split.profileB4_kap8_reset_split_certified
  Spliff.Split.productionSplitPlan_dims
  Spliff.Split.signedUnitStep_valid
  Spliff.Split.Plan.GeneralFork.delta_unit_props
  Spliff.Split.tables_bind
  Spliff.Split.extracted_or_msis
  Spliff.Split.first_fold_blocks
  Spliff.Split.agree_mix
  Spliff.Split.agree_shadow
  Spliff.Split.Plan.pin_tables
  Spliff.Split.Plan.extract_or_msis
  Spliff.Circuits.machine_code_compileDag_sound_over_Z
  Spliff.Circuits.machine_code_compileDag_complete
  Spliff.Circuits.evalCone_sound_over_Z
  Spliff.Circuits.evalCone_complete
  Spliff.Circuits.sha256_sound_over_Z
  Spliff.Circuits.simon128_sound_over_Z
  Spliff.Circuits.blake3Cone_certified
  Spliff.Circuits.blake3Body_model
  Spliff.Circuits.blake3_sound_over_Z
  Spliff.Circuits.blake3_iff
  Spliff.Circuits.blake3_descriptor_kat
  Spliff.Circuits.sha256_round_trip
  Spliff.Circuits.simon128_round_trip
  Spliff.Circuits.rvProgram_certified
  Spliff.Circuits.rvBody_model
  Spliff.Circuits.rv64im_sound_over_Z
  Spliff.Circuits.rv64im_round_trip
  Spliff.Circuits.rv64im_agrees
  Spliff.Circuits.rv64_zkvm_whole_execution_soundness
  Spliff.Circuits.rv64_four_cycle_guest_kat
  Spliff.functional_to_point
  Spliff.domain_bilinear_zero_count_le
  Spliff.Leaf.PerColInstance.leaf_closure_Fp3
  Spliff.Leaf.PerColInstance.terminalFp3_from_blocks_mod_p
  Spliff.Bus.fastRowCone_sound
  Spliff.Bus.fastRowCone_complete
  Spliff.Bus.evalRowFold_col_sound
  Spliff.Bus.logUp_zero_count_le
  Spliff.ZK.libra_sumcheck_witness_indistinguishable
  Spliff.ZK.libra_simulator_exact_bijection
  Spliff.ZK.blindedCom_fold_homomorphic
  Spliff.ZK.mlwe_uniform_pad_bijection
  Spliff.ZK.shiftTerminalNonce_bijection
  Spliff.ZK.production_rejection_regime_certified
  Spliff.ZK.production_blinding_rank_certified
  Spliff.ZK.full_zk_mlwe_libra_rejection_reduction
  Spliff.ZK.mkRealZkView_zTail_linear_homomorphic
  Spliff.ZK.concrete_zk_coin_bijection_roundtrip
  Spliff.ZK.hyb1_sim_exact_filter_count_eq
  Spliff.ZK.concrete_zk_simulator_mlwe_reduction
  Spliff.System.eval_coneWireLinExpr
  Spliff.System.evalCone_iff_linear_and_ports
  Spliff.System.inputs_zero_implies_witnessInputOnly
  Spliff.System.evalCone_padded_per_col_of_ports
  Spliff.System.stage12_per_col_bin1_extraction
  Spliff.System.spliff_succinct_end_to_end_knowledge_soundness
  Spliff.System.ComposedSystemOutcome.elim_sound
  Spliff.System.spliff_true_composed_succinct_knowledge_soundness
  Spliff.System.spliff_honest_completeness_and_liveness
  Spliff.System.spliff_zero_knowledge_simulator_hiding
  Spliff.System.spliff_logup_eval_rows_state_machine_soundness
  Spliff.System.activeShareOf_sum_mod
  Spliff.System.threshold_t_of_N_input_privacy_bijection
  Spliff.System.accountable_t_of_N_blind_delegation
  Spliff.System.spliff_domain_system_guarantees
  Spliff.System.SystemSoundnessOutcome.elim_sound
  Spliff.System.profileB4_kap8_K1024_succinct_system_soundness
  Spliff.HeterogeneousDag.vk_binding
  Spliff.HeterogeneousDag.completeness
  Spliff.HeterogeneousDag.knowledge_soundness
  Spliff.HeterogeneousDag.heterogeneous_dag_probabilistic_knowledge_soundness
  Spliff.OuterCascade.surjective_blinding_rank
  Spliff.OuterCascade.blinding_36_26
  Spliff.OuterCascade.q36_coprime_up_to_254
  Spliff.OuterCascade.lyubashevsky_seiler_single_col_sound
  Spliff.OuterCascade.general_delta_sumcheck_reduction
  Spliff.OuterCascade.cascade_multi_hop_composed_soundness

run_cmd do
  let env ← getEnv
  for mod in env.header.moduleNames, data in env.header.moduleData do
    if Name.isPrefixOf `Spliff mod then
      let mut checked : Nat := 0
      for c in data.constants do
        if let .axiomInfo _ := c then throwError "unexpected axiom {c.name}"
        if let .opaqueInfo _ := c then throwError "unexpected opaque {c.name}"
        if c.isTheorem then
          liftCoreM <| ensureStdAxioms c.name
          checked := checked + 1
      logInfo m!"{mod} checked {checked} theorem constants"
