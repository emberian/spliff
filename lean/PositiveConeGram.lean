import Lean
import PositiveConeGram.Gates
import PositiveConeGram.SchwartzZippel
import PositiveConeGram.Extraction
import PositiveConeGram.Falsifiers
import PositiveConeGram.Composition
import PositiveConeGram.TopLevel
import PositiveConeGram.Reduction
import PositiveConeGram.Gadgets

/-!
# `PositiveConeGram` — Root Entrypoint & Compile-Time Axiom Audit

Imports all eight mechanization modules of **Positive-Cone Integer Arithmetization + High-Arity
Gram Folding**:
1. `PositiveConeGram.Gates` — Positive-cone gates, topological 1-row `AND`/`FA`, 2-row 5-input
   skip-adder, `Williams–Xi` Lemma 3.3 2D `√N_lut` lookup, and `MemCheck` address monotonicity.
2. `PositiveConeGram.SchwartzZippel` — Exact `Frac` arithmetic, Theorem 2.1 off-diagonal-coupled
   matrix Gram bound, `D = [[0, 1], [1, 0]]` tightness, and `INT8`/`INT16` `< 2^-128` certificates.
3. `PositiveConeGram.Extraction` — Two-outer-root transcript quantifier order (`u_1` pre-`J`,
   `u_2` post-`J` pre-`Alpha`), `Π_Gram` `(V1)–(V7)`, zero-error completeness, Bézout centered
   modular denominator-clearing over `ℤ`, pre-`J` witness pinning (`β_uniq`), Theorem 1.1
   deterministic extraction dichotomy, affine circuit folding (`V' = L W' + c (1^T Alpha)`), and
   certified `Profile B3` & `Profile B4`.
4. `PositiveConeGram.Falsifiers` — All 4 substantive negative falsifiability teeth (`δ = 2`
   `[1, 1, 1, 3]` half-integer collapse, modular wraparound without projection, omitting `(V6)`,
   and 16-bit RNS `12289` Stage-2 coprimality failure).
5. `PositiveConeGram.Composition` — Streaming bit-plane norm-reset & compression, Peregrine-style
   leaf contraction & transpose tie lifting, full-rank ZK masked Gram soundness + Tooth 5 rank-1
   nullspace leak, deferred fixed-key genesis matrix batching, and function-private secret-circuit
   `4-LUT` (`secLut_nonneg` & `secLut_eq_zero_iff`).
6. `PositiveConeGram.TopLevel` — Whole-DAG compiler equivalence (`compileDag_complete`,
   `compileDag_sound_over_Z`, `compileDag_sat_iff`, `tooth_unconstrained_and_inputs_unsound`),
   CLT-free reflection-involution `2^{-R}` projection soundness (`rademacher_proj_tail_bound`,
   `binary_mod_proj_tail_bound`, `closed_affine_gram_soundness`), executable byte-level verifier
   & logged-ROM Fiat–Shamir soundness (`decode_encode_roundtrip`, `int8_byte_rejection_unbiased`,
   `verifyProofBytes_rejects_trailing_and_noncanonical`, `verifyProofBytes_honest_accepts`,
   `verifyProofBytes_sound_or_msis_or_bad_event`), constructive HVZK box simulator
   (`hvzk_interior_box_pointwise_uniform`, `hvzk_box_mask_tv_bound`,
   `tooth_unmasked_or_rank1_distinguishable`), and kernel-checked `decide +kernel` byte KAT suite
   (`kat_byte_verifier_suite`).
7. `PositiveConeGram.Reduction` — the `SecurityReduction` namespace, including honest
   projection moments, liveness, adaptive forking and strict profile inequalities.
8. `PositiveConeGram.Gadgets` — polynomial carries, finite root bounds, auction
   optimality, integer cuts, replicated view counts and Gram reconstruction.

The standard-axiom gate covers every public theorem. The explicit axiom
reports below include the main results of all eight modules.
-/

namespace PositiveConeGram.AxiomAudit

open Lean Elab Command

/-- Only standard Lean 4 kernel axioms (`propext`, `Classical.choice`, `Quot.sound`) are permitted. -/
def standardAxioms : Array Name := #[``propext, ``Classical.choice, ``Quot.sound]

def ensureStdAxioms (n : Name) : CoreM Unit := do
  let axs := (← collectAxioms n).qsort (toString · < toString ·)
  let bad := axs.filter (!standardAxioms.contains ·)
  let render (xs : Array Name) : String := "[" ++ ", ".intercalate (xs.toList.map toString) ++ "]"
  unless bad.isEmpty do
    throwError m!"'{n}' depends on non-standard axioms {render bad} (all axioms: {render axs})"

syntax (name := assertStdAxioms) "#assert_std_axioms" (ppSpace ident)+ : command

@[command_elab assertStdAxioms] def elabAssertStdAxioms : CommandElab
  | `(#assert_std_axioms $ids*) => do
    for id in ids do
      try
        let n ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo id
        liftCoreM <| ensureStdAxioms n
      catch e => logErrorAt id e.toMessageData
  | _ => throwUnsupportedSyntax

-- Also cover private proofs, generated equations and future additions
-- that have yet to be listed in the explicit declaration inventory.
run_cmd do
  let env ← getEnv
  for mod in env.header.moduleNames, data in env.header.moduleData do
    if Name.isPrefixOf `PositiveConeGram mod then
      let mut checked : Nat := 0
      for c in data.constants do
        if let .axiomInfo _ := c then throwError "package axiom {c.name}"
        if c.isTheorem then
          liftCoreM <| ensureStdAxioms c.name
          checked := checked + 1
      logInfo m!"{mod}: {checked} theorem constants checked"

end PositiveConeGram.AxiomAudit

open PositiveConeGram.AxiomAudit
open PositiveConeGram.Gates
open PositiveConeGram.SchwartzZippel
open PositiveConeGram.Extraction
open PositiveConeGram.Falsifiers
open PositiveConeGram.Composition
open PositiveConeGram.TopLevel
open PositiveConeGram.SecurityReduction
open PositiveConeGram.Gadgets

/-! ## Compile-Time Standard-Axiom Gate Across All Public Theorems -/

#assert_std_axioms
  -- Module 1: Gates
  mul_self_nonneg
  mul_self_eq_zero_iff
  boolDefect_nonneg
  boolDefect_eq_zero_iff
  boolDefect_even
  boolDefect_ge_two_of_non_bool
  xorInt_eq_ite_of_bits
  majInt_eq_poly_of_bits
  and_cone3_nonneg
  topological_and_one_row_iff
  and_cone3_eq_zero_iff
  topological_full_adder_one_row_iff
  full_adder_cone4_eq_zero_iff
  multi_operand_carry_cone_nonneg
  multi_operand_carry_cone_iff
  multi_operand_carry_cone_complete
  five_input_skip_adder_two_row_iff
  five_input_skip_adder_two_row_complete
  sqNorm_nonneg
  sumBoolDefect_nonneg
  sumBoolDefect_even
  sumBoolDefect_eq_zero_iff
  sumBoolDefect_eq_sqNorm_sub_sum
  psi_nonneg
  psi_even
  psi_eq_zero_or_ge_two
  psi_eq_zero_iff_isOneHot
  sqNorm_le_psi_add_one
  int_cauchy_schwarz
  bilinearMismatch_cauchy_schwarz_sq
  bilinearMismatch_two_abs_le
  lambdaLookup_ge_two_of_defect
  lambdaLookup_nonneg
  lambdaLookup_eq_zero_iff
  bitsToInt_bounds_of_bits
  memCheck_address_monotonicity_iff
  memCheck_cone_no_teleport_iff
  -- Module 2: Falsifiers
  tooth1_half_integer_cone_collapse_delta2
  tooth2_modular_wraparound_without_projection
  tooth3_omitting_v6_linear_tie_breaks_soundness
  tooth4_composite_rns_12289_coprimality_failure
  -- Module 3: SchwartzZippel
  Frac.le_def
  Frac.lt_def
  Frac.le_refl
  Frac.le_trans
  Frac.lt_of_le_of_lt
  Frac.add_le_add
  epsGramExact_le_epsGram
  countVec_total
  sumOverMat_total
  sumOverVec_fiber_bound_1
  sumOverVec_fiber_bound_2
  linear_roots_le_one
  quadratic_roots_le_two
  bilinear_roots_le_two_len_sub_one
  countVec_linear_zero_le
  countVec_quad_diag_nonzero_le
  countVec_quad_offdiag_nonzero_le
  countVec_quad_symm_nonzero_le
  countVec_kernel_minor2_le
  countGramZero_rank1_le
  countGramZero_rank2_nat_bound
  gram_zero_prob_theorem_2_1
  offDiag2_symm
  gram_zero_tight_offdiag_2x2
  int8_sym_tau17_k64_lt_2neg128
  int8_sym_tau18_k256_lt_2neg128
  int16_sym_tau9_k256_lt_2neg128
  -- Module 4: Extraction
  sumR_congr_ext
  sumR_add_ext
  sumR_sub_ext
  sumR_mul_left_ext
  sumR_mul_right_ext
  sq_nonneg
  coord_sq_le_sq
  abs_le_of_sq_le
  abs_lt_of_sq_lt
  sq_smul
  sq_neg
  sq_add
  minkowski_le
  minkowski_lt_right
  minkowski_combine_le
  minkowski_combine_lt
  extGcd_bezout
  modInv_mul_dvd_sub_one
  eq_zero_of_dvd_of_abs_lt
  ctrMod_dvd_sub
  ctrMod_emod_eq
  ctrMod_two_mul_abs_lt
  ctrMod_eq_of_dvd_sub
  wireExpansion_energy_eq_zero_iff
  two_outer_roots_preserve_quantifier_order
  quadForm_honestFold
  honest_gram_fold_complete
  row_fork_difference_relations
  denominator_clear_over_Z
  extracted_lift_unique_or_msis
  gram_fold_soundness_or_msis
  gram_fold_wire_boolean_soundness_or_msis
  foldedAffineWire_eq_combine
  honest_affine_gram_fold_complete
  affine_gram_fold_soundness_or_msis
  profileB3_certified
  profileB4_certified
  -- Module 5: Composition
  bitPlane_L_not_boolean_witness
  honest_signed_bit_decomposition_exists
  streaming_bit_reset_sound_and_shrinks
  reset_expands_at_k64_k256
  leaf_contraction_and_transpose_tie_lift
  honest_zk_masked_gram_complete
  countVec_inhomog_quad_symm_nonzero_le
  zk_masked_gram_sound_or_msis
  zk_full_rank_additive_hiding
  tooth5_rank1_blinding_nullspace_leak
  deferred_genesis_matrix_batch_sound
  secLut_ge_four_of_defect
  secLut_nonneg
  secLut_eq_zero_iff
  -- Module 6: TopLevel
  LinExpr.eval_const
  LinExpr.eval_var
  LinExpr.eval_weaken
  LinExpr.eval_vnot
  LinExpr.eval_comb
  boolToInt_bit
  two_row_zero_pin_iff
  CompiledAffineCone.affineWire_eq_rowAt_eval
  eval_sum5LinExpr
  wireSoundFor_const
  wireSoundFor_vnot
  wireSoundFor_weaken_inputBit
  wireSoundFor_weaken_andGate
  wireSoundFor_weaken_fullAdder
  wireSoundFor_weaken_skipAdder5
  wireSoundFor_preserve_virtualNot
  wireSoundFor_preserve_virtualAffine
  wireSoundFor_preserve_publicAssertEq
  wireSoundFor_preserve_publicPinBit
  wireSoundFor_inputBitWire
  wireSoundFor_andOutWire
  wireSoundFor_andVirtualXorWire
  wireSoundFor_fullAdderCarryWire
  wireSoundFor_fullAdderVirtualSumWire
  wireSoundFor_skipAdder5LowCarryWire
  wireSoundFor_skipAdder5HighCarryWire
  wireSoundFor_skipAdder5VirtualUnitWire
  allRowsBoolean_iff_affineWire_bits
  witnessOfDag_bits
  compileDag_complete
  compileDag_sound_over_Z
  compileDag_sat_iff
  tooth_unconstrained_and_inputs_unsound
  exists_coord_abs_ge_of_sq_ge
  flipSignAt_involutive
  ip_updateAt_sub
  ip_sub_flipSignAt
  rademacher_row_tail_bound
  allRangeBool_eq_true_iff
  sumOverMat_allRows_le
  rademacher_proj_tail_bound
  binary_mod_row_tail_bound
  binary_mod_proj_tail_bound
  proj_hom_implies_small_or_badProj_or_msis
  closed_affine_gram_soundness
  closed_world_k256_r256_tau18_lt_2neg128
  decodeNatLE_lt
  decodeNatLE_encodeNatLE_append
  decodeSigned64_encodeSigned64_append
  decodeResidue64_encodeResidue64_append
  decodeSeqAux_encodeSeqAux_append
  decodeSeqAux_length
  stripPrefixBytes_append
  decode_encode_roundtrip
  int8_byte_rejection_unbiased
  squeezeInt8Stream_bounds
  checkAffineGramBool_eq_true_iff
  flattenTable_length
  flattenTable_getD
  verifyProofBytes_rejects_trailing_and_noncanonical
  verifyProofBytes_honest_accepts
  verifyProofBytes_sound_or_msis_or_bad_event
  symmBoxList_length
  mem_symmBoxList_iff
  hvzk_interior_box_pointwise_uniform
  count1DMaskOutsideInterior_le
  hvzk_box_mask_tv_bound
  tooth_unmasked_or_rank1_distinguishable
  katDag_wf_and_distinct
  kat_byte_verifier_suite
  -- Module 7: Reduction
  ctrMod_eq_self_of_abs_le
  honest_bin1_variance_and_fourth_moment
  honest_bin1_markov_and_multicolumn_nonvacuous
  frac_pow_le_pow
  honest_completeness_with_salt_liveness
  binomPascal_eq_binomFast
  xof_int8_squeeze_unbiased_and_live
  hvzk_restart_loop_live_and_unbiased
  tooth6_stale_round1_restart_skew
  heavy_row_coordinate_fork_bound
  simultaneous_k_row_heavy_fiber_bound
  pre_J_rational_pinning_or_msis
  sumBin1RowNat_fiber_bound
  bin1_disjoint_coset_fractional_clearing
  unconditional_clt_free_gram_soundness
  profileB3_strict_certified
  profileB4_strict_certified
  crt_sublattice_hermite_strictly_harder
  -- Module 8: Gadgets
  polyCarryMul_expansion
  polyCarryMul_polynomial_identity
  polyCarryMul_sound_over_Z
  polyCarryMul_complete
  polyCarryMul_coeff_bound
  polyCarryMul_coeff_bound_lifts_from_mod_p
  polyCarryMul_profiles
  polyCarryMul_width_witnesses
  tooth_polyCarry_undersized_carry_wraps
  tooth_polyCarry_mod_wrap_without_carry_bound
  schwartz_zippel_univariate
  schwartz_zippel_over_Z
  polyCarryMul_root_bound
  Auction.kkt_sufficient
  Auction.clearing_interval
  Auction.kkt_necessary
  kkt_auction_global_welfare_iff
  tooth_suboptimal_fill_rejected
  tooth_one_tick_auction
  chvatal_gomory_divisions_complete
  chvatal_gomory_cut_valid_over_Z
  tooth_cut_requires_nonnegative_variables
  replicated_3server_pair_bijection
  replicated_single_worker_uniform
  tooth_two_worker_views_reconstruct
  replicated_gram_cycle_identity
  workerGram_symmetrize_odd
  replicated_gram_mod_p
  replicated_binary_gram_exact
  replicated_gram_of_shares

/-! ## Explicit `#print axioms` Reports on Selected Theorems -/

#print axioms boolDefect_nonneg
#print axioms boolDefect_eq_zero_iff
#print axioms and_cone3_eq_zero_iff
#print axioms topological_and_one_row_iff
#print axioms topological_full_adder_one_row_iff
#print axioms multi_operand_carry_cone_iff
#print axioms five_input_skip_adder_two_row_iff
#print axioms psi_eq_zero_iff_isOneHot
#print axioms sqNorm_le_psi_add_one
#print axioms lambdaLookup_nonneg
#print axioms lambdaLookup_eq_zero_iff
#print axioms memCheck_address_monotonicity_iff
#print axioms tooth1_half_integer_cone_collapse_delta2
#print axioms tooth2_modular_wraparound_without_projection
#print axioms tooth3_omitting_v6_linear_tie_breaks_soundness
#print axioms tooth4_composite_rns_12289_coprimality_failure
#print axioms gram_zero_prob_theorem_2_1
#print axioms gram_zero_tight_offdiag_2x2
#print axioms int8_sym_tau17_k64_lt_2neg128
#print axioms int8_sym_tau18_k256_lt_2neg128
#print axioms int16_sym_tau9_k256_lt_2neg128
#print axioms two_outer_roots_preserve_quantifier_order
#print axioms honest_gram_fold_complete
#print axioms denominator_clear_over_Z
#print axioms extracted_lift_unique_or_msis
#print axioms gram_fold_soundness_or_msis
#print axioms gram_fold_wire_boolean_soundness_or_msis
#print axioms honest_affine_gram_fold_complete
#print axioms affine_gram_fold_soundness_or_msis
#print axioms profileB3_certified
#print axioms profileB4_certified
#print axioms streaming_bit_reset_sound_and_shrinks
#print axioms reset_expands_at_k64_k256
#print axioms leaf_contraction_and_transpose_tie_lift
#print axioms honest_zk_masked_gram_complete
#print axioms countVec_inhomog_quad_symm_nonzero_le
#print axioms zk_masked_gram_sound_or_msis
#print axioms zk_full_rank_additive_hiding
#print axioms tooth5_rank1_blinding_nullspace_leak
#print axioms deferred_genesis_matrix_batch_sound
#print axioms secLut_nonneg
#print axioms secLut_eq_zero_iff
#print axioms compileDag_complete
#print axioms compileDag_sound_over_Z
#print axioms compileDag_sat_iff
#print axioms tooth_unconstrained_and_inputs_unsound
#print axioms exists_coord_abs_ge_of_sq_ge
#print axioms rademacher_proj_tail_bound
#print axioms binary_mod_proj_tail_bound
#print axioms closed_affine_gram_soundness
#print axioms closed_world_k256_r256_tau18_lt_2neg128
#print axioms decode_encode_roundtrip
#print axioms int8_byte_rejection_unbiased
#print axioms verifyProofBytes_rejects_trailing_and_noncanonical
#print axioms verifyProofBytes_honest_accepts
#print axioms verifyProofBytes_sound_or_msis_or_bad_event
#print axioms hvzk_interior_box_pointwise_uniform
#print axioms hvzk_box_mask_tv_bound
#print axioms tooth_unmasked_or_rank1_distinguishable
#print axioms kat_byte_verifier_suite
#print axioms ctrMod_eq_self_of_abs_le
#print axioms honest_bin1_variance_and_fourth_moment
#print axioms honest_bin1_markov_and_multicolumn_nonvacuous
#print axioms frac_pow_le_pow
#print axioms honest_completeness_with_salt_liveness
#print axioms binomPascal_eq_binomFast
#print axioms xof_int8_squeeze_unbiased_and_live
#print axioms hvzk_restart_loop_live_and_unbiased
#print axioms tooth6_stale_round1_restart_skew
#print axioms heavy_row_coordinate_fork_bound
#print axioms simultaneous_k_row_heavy_fiber_bound
#print axioms pre_J_rational_pinning_or_msis
#print axioms sumBin1RowNat_fiber_bound
#print axioms bin1_disjoint_coset_fractional_clearing
#print axioms unconditional_clt_free_gram_soundness
#print axioms profileB3_strict_certified
#print axioms profileB4_strict_certified
#print axioms crt_sublattice_hermite_strictly_harder
#print axioms polyCarryMul_expansion
#print axioms polyCarryMul_polynomial_identity
#print axioms polyCarryMul_sound_over_Z
#print axioms polyCarryMul_complete
#print axioms polyCarryMul_coeff_bound
#print axioms polyCarryMul_coeff_bound_lifts_from_mod_p
#print axioms polyCarryMul_profiles
#print axioms polyCarryMul_width_witnesses
#print axioms tooth_polyCarry_undersized_carry_wraps
#print axioms tooth_polyCarry_mod_wrap_without_carry_bound
#print axioms schwartz_zippel_univariate
#print axioms schwartz_zippel_over_Z
#print axioms polyCarryMul_root_bound
#print axioms Auction.kkt_sufficient
#print axioms Auction.clearing_interval
#print axioms Auction.kkt_necessary
#print axioms kkt_auction_global_welfare_iff
#print axioms tooth_suboptimal_fill_rejected
#print axioms tooth_one_tick_auction
#print axioms chvatal_gomory_divisions_complete
#print axioms chvatal_gomory_cut_valid_over_Z
#print axioms tooth_cut_requires_nonnegative_variables
#print axioms replicated_3server_pair_bijection
#print axioms replicated_single_worker_uniform
#print axioms tooth_two_worker_views_reconstruct
#print axioms replicated_gram_cycle_identity
#print axioms workerGram_symmetrize_odd
#print axioms replicated_gram_mod_p
#print axioms replicated_binary_gram_exact
#print axioms replicated_gram_of_shares
