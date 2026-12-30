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
import Spliff.SingleRingZeroBridge
import Spliff.UnifiedProtocol
import Spliff.DesignLaws
import Spliff.ConfidenceTheorems
import Spliff.Recursion
import Spliff.CoSpliff
import Spliff.PaymentScan
import Spliff.Srel
import Spliff.SinterVerifier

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
  Spliff.AdaptiveQrom.spliff_bona_fide_adaptive_qrom_soundness
  Spliff.AdaptiveQrom.two_sided_rotation_linear_loss_bound
  Spliff.AdaptiveQrom.OneHot.selected_columns
  Spliff.AdaptiveQrom.chen_sparse_onehot_hash_collapsing_interface
  Spliff.ZK.whiteout_mod4_challenge_unit_in_R60
  Spliff.ZK.linear_tie_zero_ct_mask_hides_nonconstant
  Spliff.ZK.stat_lhl_v4_all_255_slot_characters_bound
  Spliff.ZK.whiteout_mod4_irs_zero_tv_simulation
  Spliff.SingleRingZeroBridge.p60_prime
  Spliff.SingleRingZeroBridge.zeta16_order
  Spliff.SingleRingZeroBridge.p60_eight_slot_splitting
  Spliff.SingleRingZeroBridge.p60_lyubashevsky_seiler
  Spliff.SingleRingZeroBridge.shared_block_theorem3_prime_knowledge_soundness
  Spliff.SingleRingZeroBridge.Shared.cone_knowledge
  Spliff.SingleRingZeroBridge.Shared.homomorphic_block_fold
  Spliff.SingleRingZeroBridge.pm60_zero_bridge_succinct_composed_soundness
  Spliff.SingleRingZeroBridge.PM.pm60_honest_complete
  Spliff.SingleRingZeroBridge.PM.HV.pm60_hvzk_reduction
  Spliff.SingleRingZeroBridge.PM.HV.pm60_hvzk
  Spliff.SingleRingZeroBridge.PM.HV.accepted_hvzk_and_completeness
  Spliff.SingleRingZeroBridge.PM.challenge_units
  Spliff.SingleRingZeroBridge.PM.four_planes
  Spliff.SingleRingZeroBridge.PM.mixed_four_planes
  Spliff.InteractiveRewinding.wald_linear_disagreement_frac
  Spliff.InteractiveRewinding.runBuniqWald_calls_le
  Spliff.InteractiveRewinding.wald_repeat_until_complete_linear_uniqueness
  Spliff.InteractiveRewinding.theorem3_wald_linear_knowledge_soundness
  Spliff.UnifiedProtocol.z_onehot_linear_iff
  Spliff.UnifiedProtocol.virtual_byte_carry_add64_iff
  Spliff.UnifiedProtocol.b4_to_pm60_nowrap_sound
  Spliff.UnifiedProtocol.i32_split4_bijection
  Spliff.UnifiedProtocol.shared_b4_cross_table_prefold_sound
  Spliff.UnifiedProtocol.bliss_bimodal_unit_diff_sound
  Spliff.UnifiedProtocol.onehot_column_gather_eq
  Spliff.UnifiedProtocol.private_router_moe_shout_sound
  Spliff.UnifiedProtocol.mod4_lift_unit_diff
  Spliff.UnifiedProtocol.shout_one_chunk_linear
  Spliff.UnifiedProtocol.shared_gram_diagonal_iff
  Spliff.UnifiedProtocol.hotwire_lt_prefix_closed
  Spliff.UnifiedProtocol.hotwire_cycle_permutation_iff
  Spliff.UnifiedProtocol.gram_offdiag_eq_iff
  Spliff.UnifiedProtocol.gram_offdiag_disjoint_iff
  Spliff.UnifiedProtocol.gram_offdiag_le_iff
  Spliff.UnifiedProtocol.gram_offdiag_and_iff
  Spliff.UnifiedProtocol.nonsym_cross_block_bilin_bound
  Spliff.UnifiedProtocol.nonsym_gram_fold_kernel_bound
  Spliff.UnifiedProtocol.negacyclic_adjoint_constant_term
  Spliff.UnifiedProtocol.three_ring_constant_term_projection_sound
  Spliff.UnifiedProtocol.spliff_v03_unified_composed_soundness
  Spliff.UnifiedProtocol.spliff_v03_linked_end_to_end_soundness
  Spliff.UnifiedProtocol.norm8Int_le_sq8_pow4
  Spliff.UnifiedProtocol.spectral_norm_unit_in_R60
  Spliff.UnifiedProtocol.kronecker_bin1_fractional_clearing
  Spliff.UnifiedProtocol.two_column_hop_three_fork_sound
  Spliff.DesignLaws.cone_monotone_composition_iff
  Spliff.DesignLaws.tooth8_finite_char_defect_and_onehot_collapse
  Spliff.DesignLaws.v8_row_independent_headroom_vs_v7_row_ceiling
  Spliff.DesignLaws.tooth9_quadratic_v7_onehot_epoch_wrap
  Spliff.DesignLaws.scalar_fold_minimal_partial_state
  Spliff.DesignLaws.tooth10_r60_zero_divisor_above_unit_horizon
  Spliff.DesignLaws.tooth11_bimodal_sign_asymmetry_and_chain_ring_roots
  Spliff.DesignLaws.minimal_constant_term_ties_iff
  Spliff.DesignLaws.tooth12_single_tie_2_pow_60_ceiling
  Spliff.DesignLaws.heterogeneous_schedule_invariance
  Spliff.DesignLaws.grief_repellent_fault_localization
  Spliff.DesignLaws.flat_continuation_chain_soundness
  Spliff.DesignLaws.tooth13_rademacher_tensor_mod2_blindspot
  Spliff.ConfidenceTheorems.paley_zygmund_expect
  Spliff.ConfidenceTheorems.rademacher_fourth_moment_exact
  Spliff.ConfidenceTheorems.bin1_fourth_moment_exact
  Spliff.ConfidenceTheorems.rademacher_paley_zygmund_row
  Spliff.ConfidenceTheorems.bin1_paley_zygmund_row
  Spliff.ConfidenceTheorems.binomial_chernoff_lower_tail
  Spliff.ConfidenceTheorems.discrete_secant_quad_mgf_bound
  Spliff.ConfidenceTheorems.bin1_256_clt_free_lower_tail
  Spliff.ConfidenceTheorems.b4_wald_rank_reduction_sound
  Spliff.ConfidenceTheorems.sequential_kernel_tv_bound
  Spliff.ConfidenceTheorems.finite_precision_irs_tv_bound
  Spliff.ConfidenceTheorems.encodeOp_prefix_free
  Spliff.ConfidenceTheorems.framed_transcript_injective
  Spliff.ConfidenceTheorems.certified_v03_profiles_budget
  Spliff.ConfidenceTheorems.tensor_bin1_fractional_clearing
  Spliff.Recursion.folded_row_nowrap
  Spliff.Recursion.recursion_stage_row_nowrap
  Spliff.Recursion.residue_sound_complete
  Spliff.Recursion.small_zero_sound_complete
  Spliff.Recursion.zero_radix23_sound_complete
  Spliff.Recursion.lattice_digit_matrix_check
  Spliff.Recursion.lattice_slot_product_check
  Spliff.Recursion.squareForm_value
  Spliff.Recursion.norm_range_check
  Spliff.Recursion.norm_chain_sound_complete
  Spliff.Recursion.dot60_sound
  Spliff.Recursion.ntt16_slot8_mul_sound
  Spliff.Recursion.norm_reset_honest_fold_invariant
  Spliff.Recursion.norm_reset_parameters_as_run
  Spliff.Recursion.reset_targets_unmix_given_digit_openings
  Spliff.Recursion.fold_targets_unmix_given_ring_openings
  Spliff.Recursion.norm_reset_equations_hold_for_any_opening
  Spliff.Recursion.norm_reset_contraction
  Spliff.Recursion.reset_bound_three_steps_as_run
  Spliff.Recursion.identity_block_opens_every_target
  Spliff.Recursion.norm_reset_decider_accepts_every_target
  Spliff.Recursion.geomNodes_eq_sum_pow
  Spliff.Recursion.geomNodes_closed
  Spliff.Recursion.tree_conditional_extraction
  Spliff.Recursion.treeBudget_arithmetic
  Spliff.Recursion.chain_conditional_extraction
  Spliff.Recursion.chainBudget_arithmetic
  Spliff.PaymentScan.path_iff_row
  Spliff.PaymentScan.pair_reachable
  Spliff.PaymentScan.reset_parameters
  Spliff.CoSpliff.rep3_local_gram_decomposition
  Spliff.CoSpliff.rep3_zero_sum_mask_perfect_privacy
  Spliff.CoSpliff.rep3_any_party_corruption_privacy
  Spliff.CoSpliff.rep3_column_fold_commutes
  Spliff.CoSpliff.rep3_quadratic_round_poly_decomposition
  Spliff.CoSpliff.rep3_quadratic_round_poly_SlotE_and_Fp3
  Spliff.CoSpliff.cospliff_abort_free_lhl_opening_completeness
  Spliff.CoSpliff.stat_lhl_two_col_92_all_255_subsets_bound
  Spliff.CoSpliff.two_col_92_pm60_statistical_hiding
  Spliff.Circuits.sha256Compact_certified
  Spliff.Circuits.sha256Compact_size
  Spliff.Circuits.sha256Compact_abc
  Spliff.Circuits.blake3Compact_certified
  Spliff.Circuits.blake3Compact_size
  Spliff.Circuits.blake3Compact_kat
  Spliff.Srel.chi_theta_iff
  Spliff.Srel.theta_column
  Spliff.Srel.checkRow_bilinear_iff
  Spliff.Srel.checkedEncode_roundtrip
  Spliff.Srel.skip_correct
  Spliff.Srel.checkForwardSatisfiesMatrix_iff
  Spliff.Srel.Build.choose_correct
  Spliff.Srel.Vm.chunks_layout
  Spliff.Srel.Weighted.packTerm_spec
  Spliff.Srel.Weighted.full_sum
  Spliff.Srel.Weighted.weighted_sum_iff
  Spliff.SinterVerifier.unit_sound
  Spliff.SinterVerifier.response_norm
  Spliff.SinterVerifier.verifyWithKey_sound
  Spliff.SinterVerifier.sinterVerifyPm60_sound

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
