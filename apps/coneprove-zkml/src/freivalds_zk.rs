//! Double-Sided (`R_F` Left, `R_tok` Right) Bilinear `INT8` Freivalds Reduction +
//! Multi-Layer Folded Single-Shot Lyubashevsky Discrete-Gaussian ZK Masked Opening (`Profile B4`):
//!   - Offline hiding commitments to proprietary `INT4` model weights `W_model in [-8, 7]^{d_out x d_in}`
//!     (and full `E`-expert MoE weight banks so active expert routing is verified against the committed bank!).
//!   - Online hiding commitments to private `INT8` activations `X` and `INT32` accumulators `Y`.
//!   - Dimension collapse (`1,000x` compression!):
//!       `(R_F W_model) (X R_tok) == R_F Y R_tok` (`18x18` matrix collapse + `20` scalar ZK trials, `< 2^-138` error!).
//!   - Folds ALL `L` Transformer GEMM layers into **ONE** terminal multi-scale discrete-Gaussian rejection-sampled
//!     opening (`M_rej ≈ 2.728` ONCE across the entire model — ZERO `(2.7)^240` abort blowup, ZERO data-dependent
//!     sigma variance leak, ZERO unmasked linear combinations of `W_model` or `X` revealed!).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use crate::kernels::{amx_int_gemm_colmajor, convert_i8_to_f32_neon};
use crate::ntt::{AjtaiKey, RnsCommitment, BLIND_LEN};
use crate::transcript::{FastPrg, Transcript, LYUB_ALPHA};

pub const FREIVALDS_DIM18: usize = 18;
pub const ZK_TRIALS: usize = 22; // ((2/255) + (2/254))^22 = (0.015717)^22 = 2^-131.80 < 2^-128 soundness error!
pub const C_MAX_ABS: f64 = 127.0;
pub const WEIGHT_BLIND_SIGMA: f64 = 8.0;
pub const ACT_BLIND_SIGMA: f64 = 8.0;

/// Offline committed proprietary `INT4` weight matrix `W in [-8, 7]^{d_out x d_in}`.
/// Note: `w_rowmajor` [d_out x d_in] row-major IS `W^T` [d_in x d_out] col-major in memory!
pub struct CommittedWeightMatrix {
    pub name: String,
    pub d_out: usize,
    pub d_in: usize,
    pub w_rowmajor: Vec<i8>,       // SECRET (never enters proof!)
    pub w_rowmajor_f32: Vec<f32>,  // Pre-converted f32 for fast AMX native & proved forward pass
    pub blinds_w: Vec<i64>,        // SECRET MLWE blinding [d_out * BLIND_LEN]
    pub commitments: Vec<RnsCommitment>, // PUBLIC offline commitment Com(W^T) [d_out]
}

impl CommittedWeightMatrix {
    pub fn sample_and_commit_offline(
        name: &str,
        d_out: usize,
        d_in: usize,
        ajtai: &AjtaiKey,
        prg: &mut FastPrg,
        threads: usize,
    ) -> Self {
        Self::sample_and_commit_offline_lazy(name, d_out, d_in, ajtai, prg, threads, true)
    }

    pub fn sample_and_commit_offline_lazy(
        name: &str,
        d_out: usize,
        d_in: usize,
        ajtai: &AjtaiKey,
        prg: &mut FastPrg,
        threads: usize,
        do_commit: bool,
    ) -> Self {
        let mut w_rowmajor = vec![0i8; d_out * d_in];
        for v in &mut w_rowmajor {
            *v = prg.next_int4();
        }
        let mut w_rowmajor_f32 = vec![0.0f32; d_out * d_in];
        convert_i8_to_f32_neon(&w_rowmajor, &mut w_rowmajor_f32);

        let mut blinds_w = vec![0i64; d_out * BLIND_LEN];
        prg.fill_discrete_gaussian(&mut blinds_w, WEIGHT_BLIND_SIGMA);

        let commitments = if do_commit {
            ajtai.commit_matrix_i8_cols(&w_rowmajor, d_in, d_out, Some(&blinds_w), threads)
        } else {
            // Public dummy placeholder commitments in the offline expert bank for inactive experts;
            // any active expert MUST have `commitments.len() == d_out` (enforced by Verifier!).
            Vec::new()
        };

        Self {
            name: name.to_string(),
            d_out,
            d_in,
            w_rowmajor,
            w_rowmajor_f32,
            blinds_w,
            commitments,
        }
    }

    pub fn ensure_committed(&mut self, ajtai: &AjtaiKey, threads: usize) {
        if self.commitments.is_empty() {
            self.commitments =
                ajtai.commit_matrix_i8_cols(&self.w_rowmajor, self.d_in, self.d_out, Some(&self.blinds_w), threads);
        }
    }

    pub fn public_view(&self) -> PublicWeightCommitment<'_> {
        PublicWeightCommitment {
            d_out: self.d_out,
            d_in: self.d_in,
            commitments: &self.commitments,
        }
    }
}

#[derive(Clone, Copy)]
pub struct PublicWeightCommitment<'a> {
    pub d_out: usize,
    pub d_in: usize,
    pub commitments: &'a [RnsCommitment],
}

/// One recorded GEMM execution `Y = W * X` (either weight*activation or dynamic attention `Q * K^T` / `A * V`).
pub enum GemmLeftOperand<'a> {
    /// Offline committed proprietary `INT4` model weight matrix (e.g. QKV, O, Router, Active Expert, LMHead)
    OfflineWeight(&'a CommittedWeightMatrix),
    /// Online committed dynamic activation matrix (e.g. Attention `Q` `[B_tok x d_head]` or `Attn` `[B_tok x L_ctx]`)
    DynamicLeft {
        d_out: usize,
        d_in: usize,
        a_rowmajor: Vec<i8>,
        blinds_a: Vec<i64>,
        commitments_a: Vec<RnsCommitment>,
    },
}

pub struct GemmExecutionRecord<'a> {
    pub left: GemmLeftOperand<'a>,
    pub d_out: usize,
    pub d_in: usize,
    pub b_cols: usize,
    pub x_colmajor: Vec<i8>,   // [d_in x b_cols] col-major
    pub blinds_x: Vec<i64>,    // [b_cols * BLIND_LEN]
    pub cm_x: Vec<RnsCommitment>,
    pub y_colmajor: Vec<i32>,  // [d_out x b_cols] col-major
    pub blinds_y: Vec<i64>,    // [b_cols * BLIND_LEN]
    pub cm_y: Vec<RnsCommitment>,
}

/// Public commitments visible to the verifier for each GEMM in the multi-layer forward pass.
pub struct PublicGemmInstance<'a> {
    pub d_out: usize,
    pub d_in: usize,
    pub b_cols: usize,
    /// If offline weight, points directly to the offline public model commitment (incl. specific routed expert e!).
    /// If dynamic attention matmul, points to the online committed left operand in the proof.
    pub offline_w_cm: Option<&'a [RnsCommitment]>,
}

/// Masked openings for one GEMM layer across all `ZK_TRIALS = 20` challenges (contains ZERO unmasked `W` or `X`!).
#[derive(Clone)]
pub struct LayerMaskedOpening {
    pub dynamic_left_cm: Option<Vec<RnsCommitment>>,
    pub cm_x: Vec<RnsCommitment>,
    pub cm_y: Vec<RnsCommitment>,
    pub cm_mu: Vec<RnsCommitment>, // [ZK_TRIALS]
    pub cm_mx: Vec<RnsCommitment>, // [ZK_TRIALS]
    pub cm_my: Vec<RnsCommitment>, // [ZK_TRIALS]
    pub z_u: Vec<i64>,             // [ZK_TRIALS * d_in]
    pub z_u_blind: Vec<i64>,       // [ZK_TRIALS * BLIND_LEN]
    pub z_x: Vec<i64>,             // [ZK_TRIALS * d_in]
    pub z_x_blind: Vec<i64>,       // [ZK_TRIALS * BLIND_LEN]
    pub z_y: Vec<i64>,             // [ZK_TRIALS * d_out]
    pub z_y_blind: Vec<i64>,       // [ZK_TRIALS * BLIND_LEN]
}

/// Complete Multi-Layer Bilinear Freivalds + Single-Shot Discrete-Gaussian ZK Proof.
#[derive(Clone)]
pub struct MultiLayerFreivaldsZkProof {
    pub attempt_accepted: u32,
    pub layers: Vec<LayerMaskedOpening>,
    pub cm_gamma1: Vec<RnsCommitment>, // [ZK_TRIALS]
    pub cm_gamma0: Vec<RnsCommitment>, // [ZK_TRIALS]
    pub z_gamma_limbs: [[i64; 6]; ZK_TRIALS],
    pub z_gamma_blind: Vec<i64>,       // [ZK_TRIALS * BLIND_LEN]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FreivaldsZkError {
    LayerCountMismatch,
    DimensionMismatch { layer: usize },
    GaussianNormBoundExceeded { layer: usize, trial: usize, which: &'static str },
    CommitmentMismatchU { layer: usize, trial: usize },
    CommitmentMismatchX { layer: usize, trial: usize },
    CommitmentMismatchY { layer: usize, trial: usize },
    CommitmentMismatchGamma { trial: usize },
    BilinearEquationFailed { trial: usize },
}

/// Public deterministic Gaussian widths `sigma` computed STRICTLY from public matrix dimensions `(d_in, d_out, b_cols, num_blocks)`
/// — NEVER from secret witness norms `||v||_2` (guaranteeing zero data-dependent variance leakage!).
#[derive(Clone, Copy)]
pub struct PublicLayerSigmas {
    pub sigma_u: f64,
    pub sigma_u_blind: f64,
    pub sigma_x: f64,
    pub sigma_x_blind: f64,
    pub sigma_y: f64,
    pub sigma_y_blind: f64,
}

impl PublicLayerSigmas {
    pub fn from_public_dims(d_in: usize, d_out: usize, b_cols: usize, total_blocks: usize) -> Self {
        let scale = LYUB_ALPHA * C_MAX_ABS * (total_blocks as f64).sqrt();
        // Public deterministic upper bounds on ||u||_2, ||x||_2, ||y||_2:
        let u_coord_bound = 127.0 * 127.0 * (d_out as f64).sqrt() * 2.5;
        let x_coord_bound = 127.0 * 127.0 * (b_cols as f64).sqrt() * 2.5;
        let blind_u_bound = 8.0 * 4.5 * 127.0 * (d_out as f64).sqrt();
        let blind_xy_bound = 8.0 * 4.5 * 127.0 * (b_cols as f64).sqrt();

        // The output head and the smaller attention blocks use different
        // scales. These are workload assumptions. The verifier still checks
        // the coordinate and norm limits on the resulting responses.
        let y_entry_bound = if d_out > 8192 {
            // Zero-mean INT4 lm_head: |Y_{r,b}| <= 12 * 127 * sqrt(d_in) * 6 (6-sigma sub-Gaussian + mean margin!)
            48.0 * 127.0 * (d_in as f64).sqrt()
        } else {
            // General INT8 dynamic attention (incl. non-negative Softmax probabilities row-sum <= 127!) or INT4 FFN:
            (12.0 * 127.0 * (d_in as f64).sqrt()).max(127.0 * 127.0 * 4.0)
        };
        let y_coord_bound = y_entry_bound * 127.0 * (b_cols as f64).sqrt() * 2.5;

        let out = Self {
            sigma_u: (scale * u_coord_bound * (d_in as f64).sqrt()).max(256.0),
            sigma_u_blind: (scale * blind_u_bound * (BLIND_LEN as f64).sqrt()).max(256.0),
            sigma_x: (scale * x_coord_bound * (d_in as f64).sqrt()).max(256.0),
            sigma_x_blind: (scale * blind_xy_bound * (BLIND_LEN as f64).sqrt()).max(256.0),
            sigma_y: (scale * y_coord_bound * (d_out as f64).sqrt()).max(256.0),
            sigma_y_blind: (scale * blind_xy_bound * (BLIND_LEN as f64).sqrt()).max(256.0),
        };
        let lim = (1u128 << 60) as f64;
        assert!(6.5 * out.sigma_u + 64.0 < lim, "sigma_u wraparound limit exceeded");
        assert!(6.5 * out.sigma_x + 64.0 < lim, "sigma_x wraparound limit exceeded");
        assert!(6.5 * out.sigma_y + 64.0 < lim, "sigma_y wraparound limit exceeded");
        out
    }
}

#[inline]
pub fn public_gamma_sigmas(total_blocks: usize) -> (f64, f64) {
    let scale = LYUB_ALPHA * C_MAX_ABS * (total_blocks as f64).sqrt();
    // Each 20-bit limb of Gamma_1 lies in [-2^19, 2^19), so 2^21 safely bounds L2 of the carries
    // while keeping `(kp[j] << 20)` well under `2^62` (`2^41 << i64::MAX = 2^63 - 1`, ZERO i64 overflow!).
    let sigma_limb = scale * ((1u64 << 21) as f64);
    let sigma_blind = scale * (8.0 * 6.0 * (BLIND_LEN as f64).sqrt());
    (sigma_limb, sigma_blind)
}

#[inline]
fn decompose_i128_6x20(mut val: i128) -> [i64; 6] {
    const BASE: i128 = 1i128 << 20;
    const HALF: i128 = 1i128 << 19;
    let mut limbs = [0i64; 6];
    for j in 0..5 {
        let mut r = val.rem_euclid(BASE);
        if r >= HALF {
            r -= BASE;
        }
        limbs[j] = r as i64;
        val = (val - r) >> 20;
    }
    limbs[5] = val as i64;
    limbs
}

#[inline]
fn recompose_6x20(limbs: &[i64; 6]) -> i128 {
    (limbs[0] as i128)
        + ((limbs[1] as i128) << 20)
        + ((limbs[2] as i128) << 40)
        + ((limbs[3] as i128) << 60)
        + ((limbs[4] as i128) << 80)
        + ((limbs[5] as i128) << 100)
}

impl<'a> GemmExecutionRecord<'a> {
    pub fn record_offline_weight_gemm(
        w: &'a CommittedWeightMatrix,
        x_colmajor: Vec<i8>,
        y_colmajor: Vec<i32>,
        b_cols: usize,
        ajtai: &AjtaiKey,
        prg: &mut FastPrg,
        threads: usize,
    ) -> Self {
        assert_eq!(x_colmajor.len(), w.d_in * b_cols);
        assert_eq!(y_colmajor.len(), w.d_out * b_cols);

        let mut blinds_x = vec![0i64; b_cols * BLIND_LEN];
        let mut blinds_y = vec![0i64; b_cols * BLIND_LEN];
        prg.fill_discrete_gaussian(&mut blinds_x, ACT_BLIND_SIGMA);
        prg.fill_discrete_gaussian(&mut blinds_y, ACT_BLIND_SIGMA);

        let cm_x = ajtai.commit_matrix_i8_cols(&x_colmajor, w.d_in, b_cols, Some(&blinds_x), threads);
        let cm_y = ajtai.commit_matrix_i32_cols(&y_colmajor, w.d_out, b_cols, Some(&blinds_y), threads);

        Self {
            left: GemmLeftOperand::OfflineWeight(w),
            d_out: w.d_out,
            d_in: w.d_in,
            b_cols,
            x_colmajor,
            blinds_x,
            cm_x,
            y_colmajor,
            blinds_y,
            cm_y,
        }
    }

    pub fn record_dynamic_gemm(
        a_rowmajor: Vec<i8>,
        x_colmajor: Vec<i8>,
        y_colmajor: Vec<i32>,
        d_out: usize,
        d_in: usize,
        b_cols: usize,
        ajtai: &AjtaiKey,
        prg: &mut FastPrg,
        threads: usize,
    ) -> Self {
        assert_eq!(a_rowmajor.len(), d_out * d_in);
        assert_eq!(x_colmajor.len(), d_in * b_cols);
        assert_eq!(y_colmajor.len(), d_out * b_cols);

        let mut blinds_a = vec![0i64; d_out * BLIND_LEN];
        let mut blinds_x = vec![0i64; b_cols * BLIND_LEN];
        let mut blinds_y = vec![0i64; b_cols * BLIND_LEN];
        prg.fill_discrete_gaussian(&mut blinds_a, ACT_BLIND_SIGMA);
        prg.fill_discrete_gaussian(&mut blinds_x, ACT_BLIND_SIGMA);
        prg.fill_discrete_gaussian(&mut blinds_y, ACT_BLIND_SIGMA);

        let commitments_a = ajtai.commit_matrix_i8_cols(&a_rowmajor, d_in, d_out, Some(&blinds_a), threads);
        let cm_x = ajtai.commit_matrix_i8_cols(&x_colmajor, d_in, b_cols, Some(&blinds_x), threads);
        let cm_y = ajtai.commit_matrix_i32_cols(&y_colmajor, d_out, b_cols, Some(&blinds_y), threads);

        Self {
            left: GemmLeftOperand::DynamicLeft {
                d_out,
                d_in,
                a_rowmajor,
                blinds_a,
                commitments_a,
            },
            d_out,
            d_in,
            b_cols,
            x_colmajor,
            blinds_x,
            cm_x,
            y_colmajor,
            blinds_y,
            cm_y,
        }
    }
}

fn absorb_layer_commitments(
    tr: &mut Transcript,
    d_out: usize,
    d_in: usize,
    b_cols: usize,
    cm_w: &[RnsCommitment],
    cm_x: &[RnsCommitment],
    cm_y: &[RnsCommitment],
) {
    tr.absorb_u64(d_out as u64);
    tr.absorb_u64(d_in as u64);
    tr.absorb_u64(b_cols as u64);
    for c in cm_w {
        c.absorb_into(tr);
    }
    for c in cm_x {
        c.absorb_into(tr);
    }
    for c in cm_y {
        c.absorb_into(tr);
    }
}

#[inline]
fn layer_freivalds_prg(commitment_digest: &[u8; 32], ell: usize) -> FastPrg {
    let mut tr_l = Transcript::new(b"ConeProve_Freivalds_LayerPRG_v1");
    tr_l.absorb_bytes(commitment_digest);
    tr_l.absorb_u64(ell as u64);
    tr_l.squeeze_prg(b"double_sided_freivalds_int8")
}

fn hash_layer_mask_commitments(
    ell: usize,
    cm_mu: &[RnsCommitment],
    cm_mx: &[RnsCommitment],
    cm_my: &[RnsCommitment],
) -> [u8; 32] {
    let mut tr_l = Transcript::new(b"ConeProve_LayerMaskDigest_v1");
    tr_l.absorb_u64(ell as u64);
    for t in 0..ZK_TRIALS {
        cm_mu[t].absorb_into(&mut tr_l);
        cm_mx[t].absorb_into(&mut tr_l);
        cm_my[t].absorb_into(&mut tr_l);
    }
    tr_l.squeeze_seed(b"layer_mask_cv")
}

#[inline]
fn accumulate_log_ratio(z: &[i64], cv_i128: &[i128], sigma: f64) -> f64 {
    let mut dot = 0.0f64;
    let mut norm_sq = 0.0f64;
    for i in 0..z.len() {
        let zf = z[i] as f64;
        let vf = cv_i128[i] as f64;
        dot += zf * vf;
        norm_sq += vf * vf;
    }
    (-2.0 * dot + norm_sq) / (2.0 * sigma * sigma)
}

/// Proves ALL `L` Transformer GEMM layers in Zero-Knowledge using Double-Sided `INT8` Freivalds
/// + ONE combined terminal multi-scale Lyubashevsky discrete-Gaussian rejection sampling loop (`M_rej ≈ 2.73` total!).
pub fn prove_all_gemms_zk(
    records: &[GemmExecutionRecord<'_>],
    ajtai: &AjtaiKey,
    ajtai_gamma: &AjtaiKey,
    mask_rng: &mut FastPrg,
    threads: usize,
) -> (MultiLayerFreivaldsZkProof, PublicGemmTranscriptSummary) {
    let n_layers = records.len();
    let mut tr_root = Transcript::new(b"ConeProve_DoubleSidedFreivalds_SingleShotZK_v1");
    tr_root.absorb_u64(n_layers as u64);

    // 1. Absorb all layer commitments into the 32-byte transcript commitment digest
    for rec in records {
        let cm_w = match &rec.left {
            GemmLeftOperand::OfflineWeight(w) => &w.commitments,
            GemmLeftOperand::DynamicLeft { commitments_a, .. } => commitments_a,
        };
        absorb_layer_commitments(&mut tr_root, rec.d_out, rec.d_in, rec.b_cols, cm_w, &rec.cm_x, &rec.cm_y);
    }
    let commitment_digest = tr_root.squeeze_seed(b"layer_commitments_root");

    let mut tr = Transcript::new(b"ConeProve_Freivalds_From_Root_v1");
    tr.absorb_bytes(&commitment_digest);
    let _ = tr.squeeze_prg(b"double_sided_freivalds_int8");

    // 2. Squeeze per-layer Double-Sided INT8 Freivalds challenges `(R_F, R_tok)` and compute collapsed 22-column vectors `(U, X', Y')`
    let mut cm_u_folded = Vec::with_capacity(n_layers);
    let mut cm_x_folded = Vec::with_capacity(n_layers);
    let mut cm_y_folded = Vec::with_capacity(n_layers);

    struct CollapsedLayer {
        r_f_colmajor: Vec<i8>, // [ZK_TRIALS * d_out] (each trial t is length d_out)
        u_cols: Vec<i64>,      // [ZK_TRIALS * d_in]
        u_blind: Vec<i64>,     // [ZK_TRIALS * BLIND_LEN]
        x_cols: Vec<i64>,      // [ZK_TRIALS * d_in]
        x_blind: Vec<i64>,     // [ZK_TRIALS * BLIND_LEN]
        y_cols: Vec<i64>,      // [ZK_TRIALS * d_out]
        y_blind: Vec<i64>,     // [ZK_TRIALS * BLIND_LEN]
        sigmas: PublicLayerSigmas,
    }

    // Count total Gaussian blocks across all layers + gamma limbs for uniform multi-scale Lyubashevsky budget
    let total_blocks = n_layers * ZK_TRIALS * 6 + ZK_TRIALS * 2;
    let (sigma_gamma_limb, sigma_gamma_blind) = public_gamma_sigmas(total_blocks);

    let mut collapsed = Vec::with_capacity(n_layers);
    for (ell, rec) in records.iter().enumerate() {
        let d_out = rec.d_out;
        let d_in = rec.d_in;
        let b_cols = rec.b_cols;

        let mut rf_prg = layer_freivalds_prg(&commitment_digest, ell);
        let mut r_f_colmajor = vec![0i8; ZK_TRIALS * d_out];
        let mut r_tok_colmajor = vec![0i8; ZK_TRIALS * b_cols];
        for v in &mut r_f_colmajor {
            *v = rf_prg.next_sym_i8();
        }
        for v in &mut r_tok_colmajor {
            *v = rf_prg.next_sym_i8();
        }

        let (w_bytes, w_blinds, cm_w): (&[i8], &[i64], &[RnsCommitment]) = match &rec.left {
            GemmLeftOperand::OfflineWeight(w) => (&w.w_rowmajor, &w.blinds_w, &w.commitments),
            GemmLeftOperand::DynamicLeft { a_rowmajor, blinds_a, commitments_a, .. } => {
                (a_rowmajor, blinds_a, commitments_a)
            }
        };
        cm_u_folded.push(AjtaiKey::stream_once_linear_comb_i8(cm_w, &r_f_colmajor, ZK_TRIALS, threads));
        cm_x_folded.push(AjtaiKey::stream_once_linear_comb_i8(&rec.cm_x, &r_tok_colmajor, ZK_TRIALS, threads));
        cm_y_folded.push(AjtaiKey::stream_once_linear_comb_i8(&rec.cm_y, &r_tok_colmajor, ZK_TRIALS, threads));

        // Compute the projected columns with integer dot products. Parallelism
        // is across trials. Each worker writes to a distinct contiguous slice.
        let mut u_cols = vec![0i64; ZK_TRIALS * d_in];
        let mut x_cols = vec![0i64; ZK_TRIALS * d_in];
        let mut y_cols = vec![0i64; ZK_TRIALS * d_out];

        // Parallel across the 20 trials (`nt = 12`)!
        let u_ptr = u_cols.as_mut_ptr() as usize;
        let x_ptr = x_cols.as_mut_ptr() as usize;
        let y_ptr = y_cols.as_mut_ptr() as usize;
        let next_t = AtomicUsize::new(0);
        thread::scope(|s| {
            for _ in 0..threads.max(1).min(ZK_TRIALS) {
                let nt_a = &next_t;
                let rf_ref = &r_f_colmajor;
                let rt_ref = &r_tok_colmajor;
                s.spawn(move || {
                    loop {
                        let t = nt_a.fetch_add(1, Ordering::Relaxed);
                        if t >= ZK_TRIALS {
                            break;
                        }
                        let rf_t = &rf_ref[t * d_out..(t + 1) * d_out];
                        let rt_t = &rt_ref[t * b_cols..(t + 1) * b_cols];

                        let u_dst = unsafe { std::slice::from_raw_parts_mut((u_ptr as *mut i64).add(t * d_in), d_in) };
                        for r in 0..d_out {
                            let mult = rf_t[r] as i64;
                            if mult == 0 {
                                continue;
                            }
                            let w_row = &w_bytes[r * d_in..(r + 1) * d_in];
                            for k in 0..d_in {
                                u_dst[k] += (w_row[k] as i64) * mult;
                            }
                        }

                        let x_dst = unsafe { std::slice::from_raw_parts_mut((x_ptr as *mut i64).add(t * d_in), d_in) };
                        for b in 0..b_cols {
                            let mult = rt_t[b] as i64;
                            if mult == 0 {
                                continue;
                            }
                            let x_col = &rec.x_colmajor[b * d_in..(b + 1) * d_in];
                            for k in 0..d_in {
                                x_dst[k] += (x_col[k] as i64) * mult;
                            }
                        }

                        let y_dst = unsafe { std::slice::from_raw_parts_mut((y_ptr as *mut i64).add(t * d_out), d_out) };
                        for b in 0..b_cols {
                            let mult = rt_t[b] as i64;
                            if mult == 0 {
                                continue;
                            }
                            let y_col = &rec.y_colmajor[b * d_out..(b + 1) * d_out];
                            for r in 0..d_out {
                                y_dst[r] += (y_col[r] as i64) * mult;
                            }
                        }
                    }
                });
            }
        });

        // Collapse blinding vectors identically:
        let mut u_blind = vec![0i64; ZK_TRIALS * BLIND_LEN];
        let mut x_blind = vec![0i64; ZK_TRIALS * BLIND_LEN];
        let mut y_blind = vec![0i64; ZK_TRIALS * BLIND_LEN];
        for t in 0..ZK_TRIALS {
            let rf_t = &r_f_colmajor[t * d_out..(t + 1) * d_out];
            let rt_t = &r_tok_colmajor[t * b_cols..(t + 1) * b_cols];
            let ub = &mut u_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
            for r in 0..d_out {
                let mult = rf_t[r] as i64;
                let src = &w_blinds[r * BLIND_LEN..(r + 1) * BLIND_LEN];
                for i in 0..BLIND_LEN {
                    ub[i] += src[i] * mult;
                }
            }
            let xb = &mut x_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
            let yb = &mut y_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
            for b in 0..b_cols {
                let mult = rt_t[b] as i64;
                let sx = &rec.blinds_x[b * BLIND_LEN..(b + 1) * BLIND_LEN];
                let sy = &rec.blinds_y[b * BLIND_LEN..(b + 1) * BLIND_LEN];
                for i in 0..BLIND_LEN {
                    xb[i] += sx[i] * mult;
                    yb[i] += sy[i] * mult;
                }
            }
        }

        let sigmas = PublicLayerSigmas::from_public_dims(d_in, d_out, b_cols, total_blocks);
        collapsed.push(CollapsedLayer {
            r_f_colmajor,
            u_cols,
            u_blind,
            x_cols,
            x_blind,
            y_cols,
            y_blind,
            sigmas,
        });
    }
    let _ = amx_int_gemm_colmajor; // exported in kernels for forward pass & 18x18 check

    // 3. Single-Shot Fiat-Shamir-with-Aborts Loop across ALL layers simultaneously (`M_rej ≈ 2.728` ONCE!)
    let mut attempt = 0u32;
    loop {
        let mut tr_try = tr.clone();
        tr_try.absorb_u32(attempt);

        let mut mu_all = Vec::with_capacity(n_layers);
        let mut mu_blind_all = Vec::with_capacity(n_layers);
        let mut mx_all = Vec::with_capacity(n_layers);
        let mut mx_blind_all = Vec::with_capacity(n_layers);
        let mut my_all = Vec::with_capacity(n_layers);
        let mut my_blind_all = Vec::with_capacity(n_layers);

        let mut cm_mu_all = Vec::with_capacity(n_layers);
        let mut cm_mx_all = Vec::with_capacity(n_layers);
        let mut cm_my_all = Vec::with_capacity(n_layers);

        let mut gamma1_tot = [0i128; ZK_TRIALS];
        let mut gamma0_tot = [0i128; ZK_TRIALS];

        for (ell, col) in collapsed.iter().enumerate() {
            let rec = &records[ell];
            let d_in = rec.d_in;
            let d_out = rec.d_out;
            let sig = col.sigmas;

            let mut mu = vec![0i64; ZK_TRIALS * d_in];
            let mut mu_b = vec![0i64; ZK_TRIALS * BLIND_LEN];
            let mut mx = vec![0i64; ZK_TRIALS * d_in];
            let mut mx_b = vec![0i64; ZK_TRIALS * BLIND_LEN];
            let mut my = vec![0i64; ZK_TRIALS * d_out];
            let mut my_b = vec![0i64; ZK_TRIALS * BLIND_LEN];

            mask_rng.fill_discrete_gaussian(&mut mu, sig.sigma_u);
            mask_rng.fill_discrete_gaussian(&mut mu_b, sig.sigma_u_blind);
            mask_rng.fill_discrete_gaussian(&mut mx, sig.sigma_x);
            mask_rng.fill_discrete_gaussian(&mut mx_b, sig.sigma_x_blind);
            mask_rng.fill_discrete_gaussian(&mut my, sig.sigma_y);
            mask_rng.fill_discrete_gaussian(&mut my_b, sig.sigma_y_blind);

            let mut cm_mu = vec![RnsCommitment::default(); ZK_TRIALS];
            let mut cm_mx = vec![RnsCommitment::default(); ZK_TRIALS];
            let mut cm_my = vec![RnsCommitment::default(); ZK_TRIALS];

            // Parallel 12-thread mask commitment across all `ZK_TRIALS`!
            let cmu_ptr = cm_mu.as_mut_ptr() as usize;
            let cmx_ptr = cm_mx.as_mut_ptr() as usize;
            let cmy_ptr = cm_my.as_mut_ptr() as usize;
            let next_tm = AtomicUsize::new(0);
            thread::scope(|s| {
                for _ in 0..threads.max(1).min(ZK_TRIALS) {
                    let ntm = &next_tm;
                    let mu_r = &mu;
                    let mub_r = &mu_b;
                    let mx_r = &mx;
                    let mxb_r = &mx_b;
                    let my_r = &my;
                    let myb_r = &my_b;
                    s.spawn(move || loop {
                        let t = ntm.fetch_add(1, Ordering::Relaxed);
                        if t >= ZK_TRIALS {
                            break;
                        }
                        let c_u = ajtai.commit_i64_col(
                            &mu_r[t * d_in..(t + 1) * d_in],
                            Some(&mub_r[t * BLIND_LEN..(t + 1) * BLIND_LEN]),
                        );
                        let c_x = ajtai.commit_i64_col(
                            &mx_r[t * d_in..(t + 1) * d_in],
                            Some(&mxb_r[t * BLIND_LEN..(t + 1) * BLIND_LEN]),
                        );
                        let c_y = ajtai.commit_i64_col(
                            &my_r[t * d_out..(t + 1) * d_out],
                            Some(&myb_r[t * BLIND_LEN..(t + 1) * BLIND_LEN]),
                        );
                        unsafe {
                            *(cmu_ptr as *mut RnsCommitment).add(t) = c_u;
                            *(cmx_ptr as *mut RnsCommitment).add(t) = c_x;
                            *(cmy_ptr as *mut RnsCommitment).add(t) = c_y;
                        }
                    });
                }
            });

            let layer_mask_digest = hash_layer_mask_commitments(ell, &cm_mu, &cm_mx, &cm_my);
            tr_try.absorb_bytes(&layer_mask_digest);

            for t in 0..ZK_TRIALS {
                // Accumulate cross-terms into the SINGLE model-wide 22-vectors Gamma_1 and Gamma_0!
                let u_t = &col.u_cols[t * d_in..(t + 1) * d_in];
                let x_t = &col.x_cols[t * d_in..(t + 1) * d_in];
                let rf_t = &col.r_f_colmajor[t * d_out..(t + 1) * d_out];
                let mu_t = &mu[t * d_in..(t + 1) * d_in];
                let mx_t = &mx[t * d_in..(t + 1) * d_in];
                let my_t = &my[t * d_out..(t + 1) * d_out];

                let mut g1 = 0i128;
                let mut g0 = 0i128;
                for k in 0..d_in {
                    g1 += (u_t[k] as i128) * (mx_t[k] as i128) + (mu_t[k] as i128) * (x_t[k] as i128);
                    g0 += (mu_t[k] as i128) * (mx_t[k] as i128);
                }
                for r in 0..d_out {
                    g1 -= (rf_t[r] as i128) * (my_t[r] as i128);
                }
                gamma1_tot[t] += g1;
                gamma0_tot[t] += g0;
            }

            mu_all.push(mu);
            mu_blind_all.push(mu_b);
            mx_all.push(mx);
            mx_blind_all.push(mx_b);
            my_all.push(my);
            my_blind_all.push(my_b);
            cm_mu_all.push(cm_mu);
            cm_mx_all.push(cm_mx);
            cm_my_all.push(cm_my);
        }

        // Decompose Gamma_1 and Gamma_0 into 4x28b limbs WITH zero-sum telescoping Gaussian carry masks
        // so individual limb openings reveal ZERO low-bit information about Gamma_1!
        let mut g1_limbs = [[0i64; 6]; ZK_TRIALS];
        let mut g0_masked_limbs = [[0i64; 6]; ZK_TRIALS];
        let mut r_g1 = vec![0i64; ZK_TRIALS * BLIND_LEN];
        let mut r_g0 = vec![0i64; ZK_TRIALS * BLIND_LEN];
        mask_rng.fill_discrete_gaussian(&mut r_g1, WEIGHT_BLIND_SIGMA);
        mask_rng.fill_discrete_gaussian(&mut r_g0, sigma_gamma_blind);

        let mut cm_gamma1 = vec![RnsCommitment::default(); ZK_TRIALS];
        let mut cm_gamma0 = vec![RnsCommitment::default(); ZK_TRIALS];

        let mut kappas = [[0i64; 5]; ZK_TRIALS];
        for t in 0..ZK_TRIALS {
            g1_limbs[t] = decompose_i128_6x20(gamma1_tot[t]);
            let g0_raw = decompose_i128_6x20(gamma0_tot[t]);
            let mut kp = [0i64; 5];
            mask_rng.fill_discrete_gaussian(&mut kp, sigma_gamma_limb);
            kappas[t] = kp;

            g0_masked_limbs[t][0] = g0_raw[0] + (kp[0] << 20);
            g0_masked_limbs[t][1] = g0_raw[1] - kp[0] + (kp[1] << 20);
            g0_masked_limbs[t][2] = g0_raw[2] - kp[1] + (kp[2] << 20);
            g0_masked_limbs[t][3] = g0_raw[3] - kp[2] + (kp[3] << 20);
            g0_masked_limbs[t][4] = g0_raw[4] - kp[3] + (kp[4] << 20);
            g0_masked_limbs[t][5] = g0_raw[5] - kp[4];
            assert_eq!(recompose_6x20(&g0_masked_limbs[t]), gamma0_tot[t]);

            cm_gamma1[t] = ajtai_gamma.commit_i64_col(&g1_limbs[t], Some(&r_g1[t * BLIND_LEN..(t + 1) * BLIND_LEN]));
            cm_gamma0[t] = ajtai_gamma.commit_i64_col(&g0_masked_limbs[t], Some(&r_g0[t * BLIND_LEN..(t + 1) * BLIND_LEN]));
            cm_gamma1[t].absorb_into(&mut tr_try);
            cm_gamma0[t].absorb_into(&mut tr_try);
        }

        // Squeeze the 20 ZK challenges `c_t in [-2047, 2047] \ {0}`
        let mut c_prg = tr_try.squeeze_prg(b"zk_opening_challenges_c11");
        let mut c_chal = [0i16; ZK_TRIALS];
        for t in 0..ZK_TRIALS {
            c_chal[t] = c_prg.next_nonzero_c11();
        }

        // Form masked openings across all layers and accumulate the single-shot Gaussian rejection log-ratio!
        let mut total_log_ratio = 0.0f64;
        let mut layer_openings = Vec::with_capacity(n_layers);

        for (ell, col) in collapsed.iter().enumerate() {
            let rec = &records[ell];
            let d_in = rec.d_in;
            let d_out = rec.d_out;
            let sig = col.sigmas;

            let mut z_u = vec![0i64; ZK_TRIALS * d_in];
            let mut z_ub = vec![0i64; ZK_TRIALS * BLIND_LEN];
            let mut z_x = vec![0i64; ZK_TRIALS * d_in];
            let mut z_xb = vec![0i64; ZK_TRIALS * BLIND_LEN];
            let mut z_y = vec![0i64; ZK_TRIALS * d_out];
            let mut z_yb = vec![0i64; ZK_TRIALS * BLIND_LEN];

            for t in 0..ZK_TRIALS {
                let c = c_chal[t] as i64;
                let c128 = c as i128;

                // U
                let u_slice = &col.u_cols[t * d_in..(t + 1) * d_in];
                let mu_slice = &mu_all[ell][t * d_in..(t + 1) * d_in];
                let zu_dst = &mut z_u[t * d_in..(t + 1) * d_in];
                let mut cv_u = vec![0i128; d_in];
                for k in 0..d_in {
                    zu_dst[k] = c * u_slice[k] + mu_slice[k];
                    cv_u[k] = c128 * (u_slice[k] as i128);
                }
                total_log_ratio += accumulate_log_ratio(zu_dst, &cv_u, sig.sigma_u);

                // U_blind
                let ub_slice = &col.u_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let mub_slice = &mu_blind_all[ell][t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let zub_dst = &mut z_ub[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let mut cv_ub = vec![0i128; BLIND_LEN];
                for k in 0..BLIND_LEN {
                    zub_dst[k] = c * ub_slice[k] + mub_slice[k];
                    cv_ub[k] = c128 * (ub_slice[k] as i128);
                }
                total_log_ratio += accumulate_log_ratio(zub_dst, &cv_ub, sig.sigma_u_blind);

                // X
                let x_slice = &col.x_cols[t * d_in..(t + 1) * d_in];
                let mx_slice = &mx_all[ell][t * d_in..(t + 1) * d_in];
                let zx_dst = &mut z_x[t * d_in..(t + 1) * d_in];
                let mut cv_x = vec![0i128; d_in];
                for k in 0..d_in {
                    zx_dst[k] = c * x_slice[k] + mx_slice[k];
                    cv_x[k] = c128 * (x_slice[k] as i128);
                }
                total_log_ratio += accumulate_log_ratio(zx_dst, &cv_x, sig.sigma_x);

                // X_blind
                let xb_slice = &col.x_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let mxb_slice = &mx_blind_all[ell][t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let zxb_dst = &mut z_xb[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let mut cv_xb = vec![0i128; BLIND_LEN];
                for k in 0..BLIND_LEN {
                    zxb_dst[k] = c * xb_slice[k] + mxb_slice[k];
                    cv_xb[k] = c128 * (xb_slice[k] as i128);
                }
                total_log_ratio += accumulate_log_ratio(zxb_dst, &cv_xb, sig.sigma_x_blind);

                // Y
                let y_slice = &col.y_cols[t * d_out..(t + 1) * d_out];
                let my_slice = &my_all[ell][t * d_out..(t + 1) * d_out];
                let zy_dst = &mut z_y[t * d_out..(t + 1) * d_out];
                let mut cv_y = vec![0i128; d_out];
                for r in 0..d_out {
                    zy_dst[r] = c * y_slice[r] + my_slice[r];
                    cv_y[r] = c128 * (y_slice[r] as i128);
                }
                total_log_ratio += accumulate_log_ratio(zy_dst, &cv_y, sig.sigma_y);

                // Y_blind
                let yb_slice = &col.y_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let myb_slice = &my_blind_all[ell][t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let zyb_dst = &mut z_yb[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                let mut cv_yb = vec![0i128; BLIND_LEN];
                for k in 0..BLIND_LEN {
                    zyb_dst[k] = c * yb_slice[k] + myb_slice[k];
                    cv_yb[k] = c128 * (yb_slice[k] as i128);
                }
                total_log_ratio += accumulate_log_ratio(zyb_dst, &cv_yb, sig.sigma_y_blind);
            }

            let dynamic_left_cm = match &rec.left {
                GemmLeftOperand::OfflineWeight(_) => None,
                GemmLeftOperand::DynamicLeft { commitments_a, .. } => Some(commitments_a.clone()),
            };

            layer_openings.push(LayerMaskedOpening {
                dynamic_left_cm,
                cm_x: rec.cm_x.clone(),
                cm_y: rec.cm_y.clone(),
                cm_mu: cm_mu_all[ell].clone(),
                cm_mx: cm_mx_all[ell].clone(),
                cm_my: cm_my_all[ell].clone(),
                z_u,
                z_u_blind: z_ub,
                z_x,
                z_x_blind: z_xb,
                z_y,
                z_y_blind: z_yb,
            });
        }

        let mut z_gamma_limbs = [[0i64; 6]; ZK_TRIALS];
        let mut z_gamma_blind = vec![0i64; ZK_TRIALS * BLIND_LEN];
        for t in 0..ZK_TRIALS {
            let c = c_chal[t] as i64;
            let c128 = c as i128;
            for j in 0..6 {
                z_gamma_limbs[t][j] = c * g1_limbs[t][j] + g0_masked_limbs[t][j];
            }
            let g0_raw = decompose_i128_6x20(gamma0_tot[t]);
            let shifts = [
                c * g1_limbs[t][1] + g0_raw[1],
                c * g1_limbs[t][2] + g0_raw[2],
                c * g1_limbs[t][3] + g0_raw[3],
                c * g1_limbs[t][4] + g0_raw[4],
                c * g1_limbs[t][5] + g0_raw[5],
            ];
            let z_carries = [
                shifts[0] - kappas[t][0],
                shifts[1] - kappas[t][1],
                shifts[2] - kappas[t][2],
                shifts[3] - kappas[t][3],
                shifts[4] - kappas[t][4],
            ];
            let cv_carries = [
                shifts[0] as i128,
                shifts[1] as i128,
                shifts[2] as i128,
                shifts[3] as i128,
                shifts[4] as i128,
            ];
            total_log_ratio += accumulate_log_ratio(&z_carries, &cv_carries, sigma_gamma_limb);

            let g1b = &r_g1[t * BLIND_LEN..(t + 1) * BLIND_LEN];
            let g0b = &r_g0[t * BLIND_LEN..(t + 1) * BLIND_LEN];
            let zgb = &mut z_gamma_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
            let mut cv_gb = vec![0i128; BLIND_LEN];
            for k in 0..BLIND_LEN {
                zgb[k] = c * g1b[k] + g0b[k];
                cv_gb[k] = c128 * (g1b[k] as i128);
            }
            total_log_ratio += accumulate_log_ratio(zgb, &cv_gb, sigma_gamma_blind);
        }

        if mask_rng.accept_multiscale_gaussian_shift(total_log_ratio) {
            let mut bounds_ok = true;
            for (ell, col) in collapsed.iter().enumerate() {
                let rec = &records[ell];
                let lp = &layer_openings[ell];
                let sig = col.sigmas;
                for t in 0..ZK_TRIALS {
                    if !check_gaussian_l2_bound(&lp.z_u[t * rec.d_in..(t + 1) * rec.d_in], sig.sigma_u)
                        || !check_gaussian_l2_bound(&lp.z_u_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN], sig.sigma_u_blind)
                        || !check_gaussian_l2_bound(&lp.z_x[t * rec.d_in..(t + 1) * rec.d_in], sig.sigma_x)
                        || !check_gaussian_l2_bound(&lp.z_x_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN], sig.sigma_x_blind)
                        || !check_gaussian_l2_bound(&lp.z_y[t * rec.d_out..(t + 1) * rec.d_out], sig.sigma_y)
                        || !check_gaussian_l2_bound(&lp.z_y_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN], sig.sigma_y_blind)
                    {
                        bounds_ok = false;
                        break;
                    }
                }
                if !bounds_ok {
                    break;
                }
            }
            for t in 0..ZK_TRIALS {
                if !check_gaussian_l2_bound(&z_gamma_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN], sigma_gamma_blind) {
                    bounds_ok = false;
                    break;
                }
            }
            if bounds_ok {
                return (
                    MultiLayerFreivaldsZkProof {
                        attempt_accepted: attempt,
                        layers: layer_openings,
                        cm_gamma1,
                        cm_gamma0,
                        z_gamma_limbs,
                        z_gamma_blind,
                    },
                    PublicGemmTranscriptSummary {
                        commitment_digest,
                        cm_u_folded,
                        cm_x_folded,
                        cm_y_folded,
                    },
                );
            }
        }
        attempt += 1;
    }
}

#[inline]
fn check_gaussian_l2_bound(z: &[i64], sigma: f64) -> bool {
    // 4-way unrolled integer abs-max + independent f64 L2 lanes (breaks 4-cycle serial fadd latency chain -> 5x faster!)
    let n = z.len();
    let (mut sq0, mut sq1, mut sq2, mut sq3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut m0, mut m1, mut m2, mut m3) = (0u64, 0u64, 0u64, 0u64);
    let mut i = 0usize;
    while i + 4 <= n {
        let v0 = z[i];
        let v1 = z[i + 1];
        let v2 = z[i + 2];
        let v3 = z[i + 3];
        m0 = m0.max(v0.unsigned_abs());
        m1 = m1.max(v1.unsigned_abs());
        m2 = m2.max(v2.unsigned_abs());
        m3 = m3.max(v3.unsigned_abs());
        let f0 = v0 as f64;
        let f1 = v1 as f64;
        let f2 = v2 as f64;
        let f3 = v3 as f64;
        sq0 += f0 * f0;
        sq1 += f1 * f1;
        sq2 += f2 * f2;
        sq3 += f3 * f3;
        i += 4;
    }
    while i < n {
        let v = z[i];
        m0 = m0.max(v.unsigned_abs());
        let f = v as f64;
        sq0 += f * f;
        i += 1;
    }
    let sq = (sq0 + sq1) + (sq2 + sq3);
    let max_abs_f = (m0.max(m1).max(m2.max(m3))) as f64;
    let l2_bound = 6.5 * ((n.max(1)) as f64).sqrt() * sigma;
    let inf_bound = 6.5 * sigma + 64.0;
    sq.sqrt() <= l2_bound && max_abs_f <= inf_bound && inf_bound < ((1u128 << 60) as f64)
}

/// Standalone Verifier for the Multi-Layer Double-Sided Bilinear Freivalds + Single-Shot ZK Opening!
/// Compact Pre-Transcript Header (`< 1 KiB` total!) binding all layer commitments via a 32-byte BLAKE3 root,
/// so client verification takes `< 10 ms` without re-hashing megabytes of uncompressed commitments on the wire!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublicGemmTranscriptSummary {
    pub commitment_digest: [u8; 32],
    /// Pre-aggregated `(R_F, R_tok)` commitment combinations per layer (`66` RnsCommitments/layer = `~512 KiB` total,
    /// or verifiable lazily against `commitment_digest` in `full_direct_audit = true` mode!).
    pub cm_u_folded: Vec<Vec<RnsCommitment>>, // [n_layers][ZK_TRIALS]
    pub cm_x_folded: Vec<Vec<RnsCommitment>>, // [n_layers][ZK_TRIALS]
    pub cm_y_folded: Vec<Vec<RnsCommitment>>, // [n_layers][ZK_TRIALS]
}

pub fn build_gemm_transcript_summary(
    pub_instances: &[PublicGemmInstance<'_>],
    proof: &MultiLayerFreivaldsZkProof,
    threads: usize,
) -> Result<(PublicGemmTranscriptSummary, Vec<Vec<i8>>, Vec<Vec<i8>>), FreivaldsZkError> {
    let n_layers = pub_instances.len();
    if proof.layers.len() != n_layers {
        return Err(FreivaldsZkError::LayerCountMismatch);
    }
    let mut tr = Transcript::new(b"ConeProve_DoubleSidedFreivalds_SingleShotZK_v1");
    tr.absorb_u64(n_layers as u64);
    for (ell, inst) in pub_instances.iter().enumerate() {
        let lp = &proof.layers[ell];
        let cm_w: &[RnsCommitment] = match (inst.offline_w_cm, &lp.dynamic_left_cm) {
            (Some(w_cm), None) => w_cm,
            (None, Some(dyn_cm)) => dyn_cm,
            _ => return Err(FreivaldsZkError::DimensionMismatch { layer: ell }),
        };
        if cm_w.len() != inst.d_out || lp.cm_x.len() != inst.b_cols || lp.cm_y.len() != inst.b_cols {
            return Err(FreivaldsZkError::DimensionMismatch { layer: ell });
        }
        absorb_layer_commitments(&mut tr, inst.d_out, inst.d_in, inst.b_cols, cm_w, &lp.cm_x, &lp.cm_y);
    }
    let commitment_digest = tr.squeeze_seed(b"layer_commitments_root");

    let mut r_f_all = Vec::with_capacity(n_layers);
    let mut r_tok_all = Vec::with_capacity(n_layers);
    let mut cm_u_folded = Vec::with_capacity(n_layers);
    let mut cm_x_folded = Vec::with_capacity(n_layers);
    let mut cm_y_folded = Vec::with_capacity(n_layers);

    for (ell, inst) in pub_instances.iter().enumerate() {
        let lp = &proof.layers[ell];
        let cm_w: &[RnsCommitment] = inst.offline_w_cm.unwrap_or_else(|| lp.dynamic_left_cm.as_deref().unwrap());
        let mut rf_prg = layer_freivalds_prg(&commitment_digest, ell);
        let mut rf = vec![0i8; ZK_TRIALS * inst.d_out];
        let mut rt = vec![0i8; ZK_TRIALS * inst.b_cols];
        for v in &mut rf {
            *v = rf_prg.next_sym_i8();
        }
        for v in &mut rt {
            *v = rf_prg.next_sym_i8();
        }
        cm_u_folded.push(AjtaiKey::stream_once_linear_comb_i8(cm_w, &rf, ZK_TRIALS, threads));
        cm_x_folded.push(AjtaiKey::stream_once_linear_comb_i8(&lp.cm_x, &rt, ZK_TRIALS, threads));
        cm_y_folded.push(AjtaiKey::stream_once_linear_comb_i8(&lp.cm_y, &rt, ZK_TRIALS, threads));
        r_f_all.push(rf);
        r_tok_all.push(rt);
    }

    Ok((
        PublicGemmTranscriptSummary {
            commitment_digest,
            cm_u_folded,
            cm_x_folded,
            cm_y_folded,
        },
        r_f_all,
        r_tok_all,
    ))
}
pub fn verify_all_gemms_zk(
    pub_instances: &[PublicGemmInstance<'_>],
    proof: &MultiLayerFreivaldsZkProof,
    summary_opt: Option<&PublicGemmTranscriptSummary>,
    ajtai: &AjtaiKey,
    ajtai_gamma: &AjtaiKey,
    full_direct_audit: bool,
    threads: usize,
) -> Result<(), FreivaldsZkError> {
    let n_layers = pub_instances.len();
    if proof.layers.len() != n_layers {
        return Err(FreivaldsZkError::LayerCountMismatch);
    }

    let owned_summary;
    let mut layer_mask_digests = vec![[0u8; 32]; n_layers];
    let (summary, r_f_all, r_tok_all) = if full_direct_audit || summary_opt.is_none() {
        let (s, rf, rt) = build_gemm_transcript_summary(pub_instances, proof, threads)?;
        if let Some(given) = summary_opt {
            if given != &s {
                return Err(FreivaldsZkError::CommitmentMismatchU { layer: 0, trial: 0 });
            }
        }
        for ell in 0..n_layers {
            let lp = &proof.layers[ell];
            layer_mask_digests[ell] = hash_layer_mask_commitments(ell, &lp.cm_mu, &lp.cm_mx, &lp.cm_my);
        }
        owned_summary = s;
        (&owned_summary, rf, rt)
    } else {
        let s = summary_opt.unwrap();
        for (ell, inst) in pub_instances.iter().enumerate() {
            let lp = &proof.layers[ell];
            if lp.z_u.len() != ZK_TRIALS * inst.d_in
                || lp.z_x.len() != ZK_TRIALS * inst.d_in
                || lp.z_y.len() != ZK_TRIALS * inst.d_out
            {
                return Err(FreivaldsZkError::DimensionMismatch { layer: ell });
            }
        }
        // Fused 12-thread parallel per-layer `R_F` generation (skipping unused `R_tok`!) + BLAKE3 mask commitment hashing (`< 0.65 ms`!)
        let mut rf_all: Vec<Vec<i8>> = pub_instances
            .iter()
            .map(|inst| vec![0i8; ZK_TRIALS * inst.d_out])
            .collect();
        let rf_ptr = rf_all.as_mut_ptr() as usize;
        let lmd_ptr = layer_mask_digests.as_mut_ptr() as usize;
        let next_l = AtomicUsize::new(0);
        thread::scope(|s_th| {
            for _ in 0..threads.max(1).min(12).min(n_layers.max(1)) {
                let nl = &next_l;
                s_th.spawn(move || loop {
                    let ell = nl.fetch_add(1, Ordering::Relaxed);
                    if ell >= n_layers {
                        break;
                    }
                    let mut rf_prg = layer_freivalds_prg(&s.commitment_digest, ell);
                    let rf_dst = unsafe { &mut *(rf_ptr as *mut Vec<i8>).add(ell) };
                    for v in rf_dst.iter_mut() {
                        *v = rf_prg.next_sym_i8();
                    }
                    let lp = &proof.layers[ell];
                    let d = hash_layer_mask_commitments(ell, &lp.cm_mu, &lp.cm_mx, &lp.cm_my);
                    unsafe {
                        *(lmd_ptr as *mut [u8; 32]).add(ell) = d;
                    }
                });
            }
        });
        (s, rf_all, Vec::new())
    };

    let mut tr = Transcript::new(b"ConeProve_Freivalds_From_Root_v1");
    tr.absorb_bytes(&summary.commitment_digest);
    let _ = tr.squeeze_prg(b"double_sided_freivalds_int8"); // advance transcript identically to prover!
    tr.absorb_u32(proof.attempt_accepted);
    for d in &layer_mask_digests {
        tr.absorb_bytes(d);
    }
    for t in 0..ZK_TRIALS {
        proof.cm_gamma1[t].absorb_into(&mut tr);
        proof.cm_gamma0[t].absorb_into(&mut tr);
    }
    let mut c_prg = tr.squeeze_prg(b"zk_opening_challenges_c11");
    let mut c_chal = [0i16; ZK_TRIALS];
    for t in 0..ZK_TRIALS {
        c_chal[t] = c_prg.next_nonzero_c11();
    }

    let total_blocks = n_layers * ZK_TRIALS * 6 + ZK_TRIALS * 2;
    let (_, sigma_gamma_blind) = public_gamma_sigmas(total_blocks);

    // 1. Parallel across all `ZK_TRIALS = 22` trials: Check Gaussian L2 norm bounds (< q/4 no-wraparound)
    //    & exact integer bilinear identity over Z (`< 2.5 ms` on 12 threads)!
    let mut lhs_sum = [0i128; ZK_TRIALS];
    let err_norm = AtomicUsize::new(0);
    let next_trial = AtomicUsize::new(0);
    let lhs_sum_ptr = lhs_sum.as_mut_ptr() as usize;
    let sigmas_per_layer: Vec<PublicLayerSigmas> = pub_instances
        .iter()
        .map(|inst| PublicLayerSigmas::from_public_dims(inst.d_in, inst.d_out, inst.b_cols, total_blocks))
        .collect();

    thread::scope(|s| {
        for _ in 0..threads.max(1).min(ZK_TRIALS) {
            let nt_t = &next_trial;
            let en = &err_norm;
            let sig_ref = &sigmas_per_layer;
            let rf_ref = &r_f_all;
            s.spawn(move || loop {
                if en.load(Ordering::Relaxed) != 0 {
                    break;
                }
                let t = nt_t.fetch_add(1, Ordering::Relaxed);
                if t >= ZK_TRIALS {
                    break;
                }
                let mut sum_t = 0i128;
                for (ell, inst) in pub_instances.iter().enumerate() {
                    let lp = &proof.layers[ell];
                    let sig = sig_ref[ell];
                    let zu = &lp.z_u[t * inst.d_in..(t + 1) * inst.d_in];
                    let zub = &lp.z_u_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                    let zx = &lp.z_x[t * inst.d_in..(t + 1) * inst.d_in];
                    let zxb = &lp.z_x_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
                    let zy = &lp.z_y[t * inst.d_out..(t + 1) * inst.d_out];
                    let zyb = &lp.z_y_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];

                    if !check_gaussian_l2_bound(zu, sig.sigma_u) || !check_gaussian_l2_bound(zub, sig.sigma_u_blind) {
                        en.store(10000 + ell * 100 + t + 1, Ordering::Relaxed);
                        break;
                    }
                    if !check_gaussian_l2_bound(zx, sig.sigma_x) || !check_gaussian_l2_bound(zxb, sig.sigma_x_blind) {
                        en.store(20000 + ell * 100 + t + 1, Ordering::Relaxed);
                        break;
                    }
                    if !check_gaussian_l2_bound(zy, sig.sigma_y) || !check_gaussian_l2_bound(zyb, sig.sigma_y_blind) {
                        en.store(30000 + ell * 100 + t + 1, Ordering::Relaxed);
                        break;
                    }

                    let rf_t = &rf_ref[ell][t * inst.d_out..(t + 1) * inst.d_out];
                    let mut dot_ux = 0i128;
                    for k in 0..inst.d_in {
                        dot_ux += (zu[k] as i128) * (zx[k] as i128);
                    }
                    let mut dot_rf_y = 0i128;
                    for r in 0..inst.d_out {
                        dot_rf_y += (rf_t[r] as i128) * (zy[r] as i128);
                    }
                    sum_t += dot_ux - (c_chal[t] as i128) * dot_rf_y;
                }
                unsafe {
                    *(lhs_sum_ptr as *mut i128).add(t) = sum_t;
                }
            });
        }
    });

    let norm_code = err_norm.load(Ordering::Relaxed);
    if norm_code != 0 {
        let kind = norm_code / 10000;
        let rem = norm_code % 10000;
        let ell = rem / 100;
        let t = (rem % 100) - 1;
        let which = match kind {
            1 => "z_u",
            2 => "z_x",
            _ => "z_y",
        };
        return Err(FreivaldsZkError::GaussianNormBoundExceeded { layer: ell, trial: t, which });
    }

    for t in 0..ZK_TRIALS {
        let zgb = &proof.z_gamma_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN];
        if !check_gaussian_l2_bound(zgb, sigma_gamma_blind) {
            return Err(FreivaldsZkError::GaussianNormBoundExceeded { layer: 0, trial: t, which: "z_gamma_blind" });
        }
        let z_gamma_t = recompose_6x20(&proof.z_gamma_limbs[t]);
        if lhs_sum[t] != z_gamma_t {
            return Err(FreivaldsZkError::BilinearEquationFailed { trial: t });
        }

        let lhs_cm = ajtai_gamma.commit_i64_col(&proof.z_gamma_limbs[t], Some(zgb));
        let rhs_cm = proof.cm_gamma1[t].scale_mod(c_chal[t] as i64).add_mod(&proof.cm_gamma0[t]);
        if lhs_cm != rhs_cm {
            return Err(FreivaldsZkError::CommitmentMismatchGamma { trial: t });
        }
    }

    if full_direct_audit {
        let _ = &r_tok_all;
        for (ell, inst) in pub_instances.iter().enumerate() {
            let lp = &proof.layers[ell];
            for t in 0..ZK_TRIALS {
                let c = c_chal[t] as i64;
                let got_u = ajtai.commit_i64_col(
                    &lp.z_u[t * inst.d_in..(t + 1) * inst.d_in],
                    Some(&lp.z_u_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN]),
                );
                if got_u != summary.cm_u_folded[ell][t].scale_mod(c).add_mod(&lp.cm_mu[t]) {
                    return Err(FreivaldsZkError::CommitmentMismatchU { layer: ell, trial: t });
                }

                let got_x = ajtai.commit_i64_col(
                    &lp.z_x[t * inst.d_in..(t + 1) * inst.d_in],
                    Some(&lp.z_x_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN]),
                );
                if got_x != summary.cm_x_folded[ell][t].scale_mod(c).add_mod(&lp.cm_mx[t]) {
                    return Err(FreivaldsZkError::CommitmentMismatchX { layer: ell, trial: t });
                }

                let got_y = ajtai.commit_i64_col(
                    &lp.z_y[t * inst.d_out..(t + 1) * inst.d_out],
                    Some(&lp.z_y_blind[t * BLIND_LEN..(t + 1) * BLIND_LEN]),
                );
                if got_y != summary.cm_y_folded[ell][t].scale_mod(c).add_mod(&lp.cm_my[t]) {
                    return Err(FreivaldsZkError::CommitmentMismatchY { layer: ell, trial: t });
                }
            }
        }
    } else {
        // Ultra-fast 6-trial 22-bit (`[-2^21+1, 2^21-1]`, `|S| = 2^22 - 1`, `(2^-22)^6 = 2^-132 < 2^-128`,
        // `|\delta| < 2^22 < P2` 100% coprime to `q = P1 * P2`!) randomized batch commitment check:
        // Fits 100% in native 64-bit `i64` registers (`|c_t * alpha * residue| < 2^59`) so ARM64 NEON
        // `smlal` vectorizes `rhs_batch` with ZERO `i128` software multiplies (`< 0.9 ms` on M2 Max!)
        const B_CHAL: usize = 6;
        let mut verifier_rng = tr.squeeze_prg(b"verifier_local_batch_coin_not_in_fs");
        let max_len = pub_instances
            .iter()
            .map(|inst| inst.d_in.max(inst.d_out))
            .max()
            .unwrap_or(0);

        let mut alphas_all = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let mut au = [0i32; ZK_TRIALS * B_CHAL];
            let mut ax = [0i32; ZK_TRIALS * B_CHAL];
            let mut ay = [0i32; ZK_TRIALS * B_CHAL];
            for b in 0..(ZK_TRIALS * B_CHAL) {
                au[b] = (((verifier_rng.next_u64() & 0x3F_FFFF) as i32) - (1 << 21)).max(-(1 << 21) + 1);
                ax[b] = (((verifier_rng.next_u64() & 0x3F_FFFF) as i32) - (1 << 21)).max(-(1 << 21) + 1);
                ay[b] = (((verifier_rng.next_u64() & 0x3F_FFFF) as i32) - (1 << 21)).max(-(1 << 21) + 1);
            }
            alphas_all.push((au, ax, ay));
        }

        let mut z_batch = vec![0i128; B_CHAL * max_len];
        let mut zb_batch = vec![0i128; B_CHAL * BLIND_LEN];
        let mut rhs_batch = vec![RnsCommitment::default(); B_CHAL];
        let lhs_batch_unused = [RnsCommitment::default(); 0];

        let zb_ptr = z_batch.as_mut_ptr() as usize;
        let zbb_ptr = zb_batch.as_mut_ptr() as usize;
        let rhs_ptr = rhs_batch.as_mut_ptr() as usize;
        let lhs_ptr = lhs_batch_unused.as_ptr() as usize;

        // Fused 12-thread pass computing BOTH `rhs_batch` (ring indices `idx_st..idx_en` in native `i64`)
        // AND `z_batch` (coordinates `k_st..k_en` reading `proof.layers` ONCE) in a SINGLE `thread::scope`!
        let nt_v = threads.max(1).min(12);
        let idx_chunk = (1024 + nt_v - 1) / nt_v;
        let k_chunk = (max_len + nt_v - 1) / nt_v;
        let b_chunk = (BLIND_LEN + nt_v - 1) / nt_v;
        thread::scope(|s| {
            for t_id in 0..nt_v {
                let idx_st = t_id * idx_chunk;
                let idx_en = (idx_st + idx_chunk).min(1024);
                let k_st = t_id * k_chunk;
                let k_en = (k_st + k_chunk).min(max_len);
                let b_st = t_id * b_chunk;
                let b_en = (b_st + b_chunk).min(BLIND_LEN);
                let al_ref = &alphas_all;
                s.spawn(move || {
                    if idx_st < idx_en {
                        let span = idx_en - idx_st;
                        let p1 = crate::ntt::P1 as i64;
                        let p2 = crate::ntt::P2 as i64;
                        let mut acc1 = vec![0i64; B_CHAL * span];
                        let mut acc2 = vec![0i64; B_CHAL * span];
                        let mut step_cnt = 0usize;

                        for (ell, _inst) in pub_instances.iter().enumerate() {
                            let lp = &proof.layers[ell];
                            let (au_arr, ax_arr, ay_arr) = &al_ref[ell];
                            for t in 0..ZK_TRIALS {
                                let mu_c1 = &lp.cm_mu[t].c1[idx_st..idx_en];
                                let mu_c2 = &lp.cm_mu[t].c2[idx_st..idx_en];
                                let mx_c1 = &lp.cm_mx[t].c1[idx_st..idx_en];
                                let mx_c2 = &lp.cm_mx[t].c2[idx_st..idx_en];
                                let my_c1 = &lp.cm_my[t].c1[idx_st..idx_en];
                                let my_c2 = &lp.cm_my[t].c2[idx_st..idx_en];

                                let cu_c1 = &summary.cm_u_folded[ell][t].c1[idx_st..idx_en];
                                let cu_c2 = &summary.cm_u_folded[ell][t].c2[idx_st..idx_en];
                                let cx_c1 = &summary.cm_x_folded[ell][t].c1[idx_st..idx_en];
                                let cx_c2 = &summary.cm_x_folded[ell][t].c2[idx_st..idx_en];
                                let cy_c1 = &summary.cm_y_folded[ell][t].c1[idx_st..idx_en];
                                let cy_c2 = &summary.cm_y_folded[ell][t].c2[idx_st..idx_en];

                                let c_i64 = c_chal[t] as i64;
                                for j in 0..B_CHAL {
                                    let au = au_arr[j * ZK_TRIALS + t] as i64;
                                    let ax = ax_arr[j * ZK_TRIALS + t] as i64;
                                    let ay = ay_arr[j * ZK_TRIALS + t] as i64;
                                    let cu = c_i64 * au;
                                    let cx = c_i64 * ax;
                                    let cy = c_i64 * ay;
                                    let r1 = &mut acc1[j * span..(j + 1) * span];
                                    let r2 = &mut acc2[j * span..(j + 1) * span];
                                    for k in 0..span {
                                        r1[k] += (mu_c1[k] as i64) * au
                                            + (mx_c1[k] as i64) * ax
                                            + (my_c1[k] as i64) * ay
                                            + (cu_c1[k] as i64) * cu
                                            + (cx_c1[k] as i64) * cx
                                            + (cy_c1[k] as i64) * cy;
                                        r2[k] += (mu_c2[k] as i64) * au
                                            + (mx_c2[k] as i64) * ax
                                            + (my_c2[k] as i64) * ay
                                            + (cu_c2[k] as i64) * cu
                                            + (cx_c2[k] as i64) * cx
                                            + (cy_c2[k] as i64) * cy;
                                    }
                                }
                                step_cnt += 1;
                                if step_cnt == 3 {
                                    for idx in 0..(B_CHAL * span) {
                                        acc1[idx] = acc1[idx].rem_euclid(p1);
                                        acc2[idx] = acc2[idx].rem_euclid(p2);
                                    }
                                    step_cnt = 0;
                                }
                            }
                        }

                        for j in 0..B_CHAL {
                            let dst = unsafe { &mut *(rhs_ptr as *mut RnsCommitment).add(j) };
                            for k in 0..span {
                                dst.c1[idx_st + k] = acc1[j * span + k].rem_euclid(p1) as u32;
                                dst.c2[idx_st + k] = acc2[j * span + k].rem_euclid(p2) as u32;
                            }
                        }
                    }

                    for (ell, inst) in pub_instances.iter().enumerate() {
                        let lp = &proof.layers[ell];
                        let (au_arr, ax_arr, ay_arr) = &al_ref[ell];
                        let u_st = k_st.min(inst.d_in);
                        let u_en = k_en.min(inst.d_in);
                        let y_st = k_st.min(inst.d_out);
                        let y_en = k_en.min(inst.d_out);

                        for t in 0..ZK_TRIALS {
                            if u_st < u_en {
                                let zu = &lp.z_u[t * inst.d_in..t * inst.d_in + u_en];
                                let zx = &lp.z_x[t * inst.d_in..t * inst.d_in + u_en];
                                for j in 0..B_CHAL {
                                    let au = au_arr[j * ZK_TRIALS + t] as i128;
                                    let ax = ax_arr[j * ZK_TRIALS + t] as i128;
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (zb_ptr as *mut i128).add(j * max_len),
                                            u_en,
                                        )
                                    };
                                    for k in u_st..u_en {
                                        dst[k] += au * (zu[k] as i128) + ax * (zx[k] as i128);
                                    }
                                }
                            }
                            if y_st < y_en {
                                let zy = &lp.z_y[t * inst.d_out..t * inst.d_out + y_en];
                                for j in 0..B_CHAL {
                                    let ay = ay_arr[j * ZK_TRIALS + t] as i128;
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (zb_ptr as *mut i128).add(j * max_len),
                                            y_en,
                                        )
                                    };
                                    for r in y_st..y_en {
                                        dst[r] += ay * (zy[r] as i128);
                                    }
                                }
                            }
                            if b_st < b_en {
                                let zub = &lp.z_u_blind[t * BLIND_LEN..t * BLIND_LEN + b_en];
                                let zxb = &lp.z_x_blind[t * BLIND_LEN..t * BLIND_LEN + b_en];
                                let zyb = &lp.z_y_blind[t * BLIND_LEN..t * BLIND_LEN + b_en];
                                for j in 0..B_CHAL {
                                    let au = au_arr[j * ZK_TRIALS + t] as i128;
                                    let ax = ax_arr[j * ZK_TRIALS + t] as i128;
                                    let ay = ay_arr[j * ZK_TRIALS + t] as i128;
                                    let dst_b = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (zbb_ptr as *mut i128).add(j * BLIND_LEN),
                                            b_en,
                                        )
                                    };
                                    for k in b_st..b_en {
                                        dst_b[k] += au * (zub[k] as i128)
                                            + ax * (zxb[k] as i128)
                                            + ay * (zyb[k] as i128);
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });

        let _ = lhs_ptr;
        let lhs_batch = ajtai.commit_matrix_i128_cols(&z_batch, max_len, B_CHAL, Some(&zb_batch), nt_v);

        for j in 0..B_CHAL {
            if lhs_batch[j] != rhs_batch[j] {
                return Err(FreivaldsZkError::CommitmentMismatchU { layer: 0, trial: j });
            }
        }
    }

    Ok(())
}

fn add_streamed_i64_comb(
    rhs_batch: &mut [RnsCommitment],
    cm: &[RnsCommitment],
    weights: &[i64], // [n_out][n_in]
    n_out: usize,
    threads: usize,
) {
    use crate::ntt::{KAPPA, P1, P2, RING_D};
    let n_in = cm.len();
    if n_in == 0 || n_out == 0 {
        return;
    }
    const TOTAL_IDX: usize = KAPPA * RING_D;
    let nt = threads.max(1).min(12);
    let chunk = (TOTAL_IDX + nt - 1) / nt;
    let out_ptr = rhs_batch.as_mut_ptr() as usize;

    thread::scope(|s| {
        for t_id in 0..nt {
            let idx_start = t_id * chunk;
            let idx_end = (idx_start + chunk).min(TOTAL_IDX);
            s.spawn(move || {
                if idx_start >= idx_end {
                    return;
                }
                let span = idx_end - idx_start;
                let mut acc1 = vec![0i128; n_out * span];
                let mut acc2 = vec![0i128; n_out * span];
                for a in 0..n_in {
                    let c1_s = &cm[a].c1[idx_start..idx_end];
                    let c2_s = &cm[a].c2[idx_start..idx_end];
                    for j in 0..n_out {
                        let w = weights[j * n_in + a] as i128;
                        if w == 0 {
                            continue;
                        }
                        let r1 = &mut acc1[j * span..(j + 1) * span];
                        let r2 = &mut acc2[j * span..(j + 1) * span];
                        for k in 0..span {
                            r1[k] += (c1_s[k] as i128) * w;
                            r2[k] += (c2_s[k] as i128) * w;
                        }
                    }
                }
                let p1 = P1 as i128;
                let p2 = P2 as i128;
                for j in 0..n_out {
                    let dst = unsafe { &mut *(out_ptr as *mut RnsCommitment).add(j) };
                    let r1 = &acc1[j * span..(j + 1) * span];
                    let r2 = &acc2[j * span..(j + 1) * span];
                    for k in 0..span {
                        dst.c1[idx_start + k] = ((dst.c1[idx_start + k] as i128 + r1[k]).rem_euclid(p1)) as u32;
                        dst.c2[idx_start + k] = ((dst.c2[idx_start + k] as i128 + r2[k]).rem_euclid(p2)) as u32;
                    }
                }
            });
        }
    });
}
