import Lean
import PositiveConeGram.Gates
import PositiveConeGram.SchwartzZippel
import PositiveConeGram.Extraction
import PositiveConeGram.Falsifiers
import PositiveConeGram.Composition
import PositiveConeGram.TopLevel
import PositiveConeGram.Reduction
import PositiveConeGram.Gadgets
import PositiveConeGram.GameExtractor

/-!
# `PositiveConeGram` — Root Entrypoint & Compile-Time Axiom Audit

Imports all nine mechanization modules of **Positive-Cone Integer Arithmetization + High-Arity
Gram Folding**:
1. `PositiveConeGram.Gates` — Integer cones for the SREL schedule and sparse row checker,
   four- and five-bit PopCount, two-row SkipAdd, direct and folded headroom, exact UInt64
   accumulation, 2D lookup, and `MemCheck` address monotonicity.
2. `PositiveConeGram.SchwartzZippel` — Exact `Frac` arithmetic, Theorem 2.1 off-diagonal-coupled
   matrix Gram bound, affine fibers of a nonsingular minor, sharp padded kernels, and `INT8`/`INT16` `< 2^-128` certificates.
3. `PositiveConeGram.Extraction` — Two-outer-root transcript quantifier order (`u_1` pre-`J`,
   `u_2` post-`J` pre-`Alpha`), `Π_Gram` `(V1)–(V7)`, zero-error completeness, Bézout centered
   modular denominator-clearing over `ℤ`, pre-`J` witness pinning (`β_uniq`), Theorem 1.1
   deterministic extraction dichotomy, affine and per-column public-I/O `(V1)–(V8)` circuit
   folding (`per_column_public_io_gram_soundness_or_msis`), and certified `Profile B3` & `Profile B4`
   (`bProj < theta`).
4. `PositiveConeGram.Falsifiers` — Counterexamples at the half-modulus, first modular
   zero and word overflow, plus rank-one, diagonal-only and compressor boundaries (`δ = 2` `[1, 1, 1, 3]`
   half-integer collapse, modular wraparound without projection, omitting `(V6)`, 16-bit RNS `12289`
   Stage-2 coprimality failure, and Tooth 7 1-sparse `w = θ · e_0` bypass when `R · θ^2 ≤ B_proj^2`).
5. `PositiveConeGram.Composition` — Streaming bit-plane norm-reset & compression, transpose tie
   identity, modular-to-`ℤ` zero lift, finite bilinear contraction count, full-rank ZK masked Gram
   soundness + Tooth 5 rank-1 nullspace leak, deferred fixed-key genesis matrix batching, and
   function-private secret-circuit `4-LUT` (`secLut_nonneg` & `secLut_eq_zero_iff`).
6. `PositiveConeGram.TopLevel` — Whole-DAG compiler equivalence (`compileDag_complete`,
   `compileDag_sound_over_Z`, `compileDag_sat_iff`, `tooth_unconstrained_and_inputs_unsound`),
   reflection-involution `2^{-R}` projection tail bounds & union-counted `BadProjEvent` bound
   (`countBadProjEvent_le_K_mul_twoNeg_R`, `closed_affine_gram_soundness`), executable byte-level
   verifier & anchor-transcript + rewound-fork soundness (`decode_encode_roundtrip`,
   `int8_byte_rejection_unbiased`, `verifyProofBytes_rejects_trailing_and_noncanonical`,
   `verifyProofBytes_honest_accepts`, `verifyProofBytes_sound_or_msis_or_bad_event`), box-masking
   bijection & exterior count (`hvzk_interior_box_pointwise_uniform`, `hvzk_box_mask_tv_bound`,
   `tooth_unmasked_or_rank1_distinguishable`), and kernel-checked `decide +kernel` byte KAT suite
   (`kat_byte_verifier_suite`).
7. `PositiveConeGram.Reduction` — `SecurityReduction` namespace: honest `Bin_1` projection moments,
   liveness, coordinate forking, disjoint-coset & 1-sparse `Bin_1` tail bounds
   (`bin1_one_sparse_tail_bound`), cleared-denominator soundness (`cleared_denominator_gram_soundness`),
   strict profile checks, and CRT sublattice Hermite exponent comparison (`crt_sublattice_hermite_exponent_lt`).
8. `PositiveConeGram.Gadgets` — polynomial carries, finite root bounds, auction optimality, integer
   cuts, replicated view counts and Gram reconstruction.
9. `PositiveConeGram.GameExtractor` — Constructive adversary rewinding & interactive knowledge
   soundness (Theorem 3: `countAnyIsolatedRow_le`, `exists_distinct_row_fork`, `buildRowRewindFamily`,
   `adversary_heavy_accept_extracts_witness_or_msis`,
   `adversary_per_column_public_io_extracts_witness_or_msis`, and
   `two_stage_adversary_knowledge_soundness`).

The standard-axiom gate covers every theorem in every `PositiveConeGram.*` module.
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
        if let .opaqueInfo _ := c then throwError "package opaque {c.name}"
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
open PositiveConeGram.GameExtractor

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
  bilinear_product_cone_nonneg
  bilinear_product_cone_iff
  bilinear_product_cone_left
  bilinear_product_cone_right
  bilinear_product_cone_bits
  bilinear_product_cone_forms_iff
  topological_full_adder_one_row_iff
  full_adder_cone4_eq_zero_iff
  multi_operand_carry_cone_nonneg
  multi_operand_carry_cone_iff
  multi_operand_carry_cone_complete
  five_input_skip_adder_two_row_iff
  five_input_skip_adder_two_row_complete
  fifteen_input_popcount_cone_iff
  fifteen_input_popcount_three_row_iff
  fifteen_input_popcount_cone_complete
  thirtyone_input_popcount_cone_iff
  thirtyone_input_popcount_four_row_iff
  thirtyone_input_popcount_cone_complete
  thirtyone_input_popcount_four_row_complete
  popcount15_zero_and_iff
  popcount31_zero_and_iff
  sumBoolDefect_eq_zero_iff_bounds
  bits_and_sum_one_iff_isOneHot
  finSum_nonneg
  finSum_eq_zero_iff_of_nonneg
  Srel.bit_cases
  Srel.linear_iff
  Srel.hint_iff
  Srel.and_iff
  Srel.and_bit_iff
  Srel.xor_iff
  Srel.not_iff
  Srel.maj3_iff
  Srel.skipAdd_iff
  Srel.sum_bits_bounds
  Srel.skipAdd5_7_iff
  Srel.skip_forward_iff
  Srel.binary_row_iff
  Srel.popCount_zero_and_iff
  Srel.popcountForward_iff
  Srel.linear_row_iff
  Srel.affineBit_iff
  Srel.product_iff
  Srel.weighted_iff
  Srel.bilinearProduct_iff
  Srel.weight_bounds
  Srel.weighted_sum_bounds
  Srel.weighted_fits_i128
  Srel.weighted_direct_headroom
  Srel.folded_headroom
  Defect.boolDefect_le
  Defect.sum_le
  Defect.worst_case
  Defect.uniform_cap_iff
  Defect.accumulate_mod
  Defect.accumulate_exact_iff
  Defect.mod_p60_zero_iff
  Defect.accumulate_prefix
  Defect.uniform_prefix_iff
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
  tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta
  -- Compatibility name for the same sparse-vector theorem.
  tooth7_sparse_theta_passes_when_R_theta_sq_le_bProj_sq
  tooth_p60_half_boundary
  tooth_p60_first_zero
  tooth_u64_first_wrap
  tooth_weighted_shift_boundary
  tooth_compressor_arity
  tooth_rank_one_coupling
  tooth_diagonal_only_gram
  -- Module 3: SchwartzZippel
  -- Definitional rewrites used by the arithmetic proofs.
  Frac.le_def
  Frac.lt_def
  Frac.le_refl
  Frac.le_trans
  Frac.lt_of_le_of_lt
  Frac.add_le_add
  epsGramExact_le_epsGram
  sumR_congr
  sumR_add
  sumR_mul_left
  sumR_mul_right
  sumR_const
  sumR_zero_const
  sumR_mono
  sumR_le_const
  sumR_comm
  sumR_extract_one
  listSumNat_const
  listSumNat_le
  listSumNat_add
  sumOverVec_const
  sumOverVec_le
  sumOverVec_add
  sumOverVec_mul_right
  sumOverVec_comm_listSum
  sumOverVec_congr
  sumOverMat_congr
  sumOverMat_add
  sumOverMat_const
  allRangeBool_spec
  matVec_minor2_pinning_iff
  offdiag_nonzero_minor
  countVec_matVec_eq_minor2_le
  countVec_kernel_offdiag_le
  sumOverMat_le
  sumOverMat_prod_pred
  kernel_offDiag2_iff
  countVec_kernel_offDiag2_eq
  gram_zero_offdiag2_iff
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
  ip_self_eq_sum_iff_bits
  wireExpansion_energy_eq_sum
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
  foldedPerColAffineWire_eq_combine
  honest_per_column_public_io_gram_complete
  countMatLinearZero_le
  per_column_public_io_gram_soundness_or_msis
  per_column_public_io_v8_fork_soundness_or_msis
  profileB3_certified
  profileB4_certified
  -- Module 5: Composition
  bitPlane_L_not_boolean_witness
  honest_signed_bit_decomposition_exists
  streaming_bit_reset_sound_and_shrinks
  reset_expands_at_k64_k256
  transpose_tie_identity_over_Z
  mod_p_zero_lifts_to_Z_of_abs_lt_half
  bilinear_contraction_zero_count_le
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
  -- Definitional conversion between the row and matrix APIs.
  CompiledAffineCone.affineWire_eq_rowAt_eval
  eval_sum5LinExpr
  eval_sum7LinExpr
  wireSoundFor_const
  wireSoundFor_vnot
  wireSoundFor_weaken_inputBit
  wireSoundFor_weaken_andGate
  wireSoundFor_weaken_fullAdder
  wireSoundFor_weaken_skipAdder5
  wireSoundFor_weaken_skipAdder7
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
  wireSoundFor_skipAdder7LowCarryWire
  wireSoundFor_skipAdder7HighCarryWire
  wireSoundFor_skipAdder7VirtualUnitWire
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
  anyRangeBool_eq_true_iff
  badProjEventBool_eq_true_iff
  countBadProjEvent_le_K_mul_twoNeg_R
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
  Bin1.sumBin1MatNat_const
  Bin1.sumBin1MatNat_add
  Bin1.sumBin1MatNat_le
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
  bin1_one_sparse_tail_bound
  cleared_denominator_gram_soundness
  profileB3_strict_certified
  profileB4_strict_certified
  profileB3_strict_kap8_certified
  profileB4_strict_kap8_certified
  crt_sublattice_hermite_exponent_lt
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
  Auction.feasible_zero
  Auction.regime_best
  Auction.Regime.bounds_and_disjoint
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
  -- Module 9: GameExtractor
  setMatRow_idem
  setMatRow_getMatRow
  setMatRow_updateCol
  inAlphabetMat_setMatRow
  alphaBounded_of_inAlphabetMat
  sumOverVec_sum_updateAt
  sumOverMat_sumOverVec_setMatRow
  rowFiberAcceptCount_setMatRow
  countIsolatedRow_le
  countAnyIsolatedRow_le
  acceptCount_le_nonIsolated_add_isolated
  exists_of_sumOverVec_pos
  exists_of_sumOverMat_pos
  exists_distinct_row_fork
  checkGramBool_eq_true_iff
  checkPerColPublicIoGramBool_eq_true_iff
  buildRowRewindFamily_isBlackBox
  buildPerColPublicIoRewindFamily_isBlackBox
  rewind_families_agree_or_msis
  never_accepting_stage2_blackbox_outcome_false
  adversary_heavy_accept_extracts_witness_or_msis
  adversary_per_column_public_io_extracts_witness_or_msis
  two_stage_adversary_knowledge_soundness
  never_accepting_two_stage_bin1_outcome_false
  two_stage_bin1_strict_knowledge_soundness
  msisCollisionLeBool_eq_true_iff
  validExtractedWitnessBool_eq_true_iff
  runTwoStageBin1Extractor_sound
  exists_winning_coins_runTwoStageBin1Extractor
  int8ChallengeAlphabet_nodup
  int8ChallengeAlphabet_length
  validChallengeAlphabet_int8_of_strict
  profileB4_strict_M20_K256_two_stage_soundness
  profileB3_strict_M20_K256_two_stage_soundness
  profileB4_strict_kap8_K1024_two_stage_soundness
  profileB4_strict_kap8_sha64k_K1024_two_stage_soundness
  energy_nonneg
  sum_energy_eq_zero_iff
  honest_twoRootTranscript_complete
  Stage2PerColBlackBoxOutcome.elim_sound
  TwoStageBinaryBlackBoxOutcome.elim_sound

/-! ## Explicit `#print axioms` Reports on Selected Theorems -/

#print axioms boolDefect_nonneg
#print axioms boolDefect_eq_zero_iff
#print axioms and_cone3_eq_zero_iff
#print axioms topological_and_one_row_iff
#print axioms topological_full_adder_one_row_iff
#print axioms multi_operand_carry_cone_iff
#print axioms five_input_skip_adder_two_row_iff
#print axioms fifteen_input_popcount_cone_iff
#print axioms fifteen_input_popcount_three_row_iff
#print axioms fifteen_input_popcount_cone_complete
#print axioms thirtyone_input_popcount_cone_iff
#print axioms thirtyone_input_popcount_four_row_iff
#print axioms thirtyone_input_popcount_cone_complete
#print axioms thirtyone_input_popcount_four_row_complete
#print axioms psi_eq_zero_iff_isOneHot
#print axioms sqNorm_le_psi_add_one
#print axioms lambdaLookup_nonneg
#print axioms lambdaLookup_eq_zero_iff
#print axioms memCheck_address_monotonicity_iff
#print axioms tooth1_half_integer_cone_collapse_delta2
#print axioms tooth2_modular_wraparound_without_projection
#print axioms tooth3_omitting_v6_linear_tie_breaks_soundness
#print axioms tooth4_composite_rns_12289_coprimality_failure
#print axioms tooth7_sparse_theta_passes_when_bProj_ge_sqrtR_theta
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
#print axioms honest_per_column_public_io_gram_complete
#print axioms per_column_public_io_gram_soundness_or_msis
#print axioms per_column_public_io_v8_fork_soundness_or_msis
#print axioms profileB3_certified
#print axioms profileB4_certified
#print axioms streaming_bit_reset_sound_and_shrinks
#print axioms reset_expands_at_k64_k256
#print axioms transpose_tie_identity_over_Z
#print axioms mod_p_zero_lifts_to_Z_of_abs_lt_half
#print axioms bilinear_contraction_zero_count_le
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
#print axioms countBadProjEvent_le_K_mul_twoNeg_R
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
#print axioms bin1_one_sparse_tail_bound
#print axioms cleared_denominator_gram_soundness
#print axioms profileB3_strict_certified
#print axioms profileB4_strict_certified
#print axioms profileB3_strict_kap8_certified
#print axioms profileB4_strict_kap8_certified
#print axioms crt_sublattice_hermite_exponent_lt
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
#print axioms sumOverMat_sumOverVec_setMatRow
#print axioms countAnyIsolatedRow_le
#print axioms exists_distinct_row_fork
#print axioms never_accepting_stage2_blackbox_outcome_false
#print axioms adversary_heavy_accept_extracts_witness_or_msis
#print axioms adversary_per_column_public_io_extracts_witness_or_msis
#print axioms two_stage_adversary_knowledge_soundness
#print axioms never_accepting_two_stage_bin1_outcome_false
#print axioms two_stage_bin1_strict_knowledge_soundness
#print axioms runTwoStageBin1Extractor_sound
#print axioms exists_winning_coins_runTwoStageBin1Extractor
#print axioms profileB4_strict_M20_K256_two_stage_soundness
#print axioms profileB3_strict_M20_K256_two_stage_soundness
#print axioms profileB4_strict_kap8_K1024_two_stage_soundness
#print axioms profileB4_strict_kap8_sha64k_K1024_two_stage_soundness
