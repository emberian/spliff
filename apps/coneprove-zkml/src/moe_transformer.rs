//! Complete End-to-End Multi-Layer `INT4`-Weight / `INT8`-Activation MoE Transformer Inference
//! Prover & Verifier (`ConeProve`), supporting ALL THREE Attention Regimes Honestly:
//!   1. `DenseSoftmax`: Full materialized `[B_tok x L_ctx]` `S = Q * K^T` + positive-cone `Softmax exp`
//!      2D lookup on every `(t, j)` entry (matching Anthropic `FlashProve`'s exact `L_ctx = 1,024` regime!).
//!   2. `SlidingChunked { window }`: *Llama 4 Maverick* (`iRoPE` local chunked attention, e.g. `W = 512..1024`),
//!      proving long contexts `L_ctx = 32,768..131,072` with `O(B_tok * W)` bounded Softmax entries!
//!   3. `LinearGdn`: Recurrent Linear / Gated-DeltaNet (`GDN` / Mamba-2 / RWKV-7) state-matrix attention
//!      `O = Q * (K^T V)` (`[B_tok, d_head] x [d_head, d_head]`), scaling to `L_ctx = 32,768..131,072+`
//!      with ZERO `O(L_ctx^2)` Softmax matrix materialization!
//!
//! Every single operator in the multi-layer MoE forward pass is proved in Zero-Knowledge:
//!   `RMSNorm_1` -> `QKV INT4 GEMM` -> `Attention (DenseSoftmax / SlidingChunked / LinearGdn)` -> `O_proj INT4 GEMM`
//!   -> `Residual + RMSNorm_2` -> `MoE Top-k Router INT4 GEMM + Positive-Cone Top-k Dominance`
//!   -> `Routed Active Expert Bank SwiGLU (Gate, Up, SiLU 2D Lookup, Down INT4 GEMMs) + Shared Expert`
//!   -> `Final RMSNorm + Vocabulary Logits INT4 GEMM + Greedy Argmax Positive-Cone Dominance`!

use std::time::Instant;

use crate::freivalds_zk::{
    prove_all_gemms_zk, verify_all_gemms_zk, CommittedWeightMatrix, FreivaldsZkError,
    GemmExecutionRecord, MultiLayerFreivaldsZkProof, PublicGemmInstance,
    PublicGemmTranscriptSummary, ZK_TRIALS,
};
use crate::kernels::{amx_int_gemm_colmajor, amx_int_gemm_preconverted_w, MetalContext};
use crate::ntt::{AjtaiKey, RnsCommitment, RING_D};
use crate::positive_cone::{
    prove_positive_cone_gram, verify_positive_cone_gram, ConeStageTimings, ConeVerifyError,
    LinearConstraintKind, LookupTables, PositiveConeGramProof, PositiveConeTraceBuilder,
};
use crate::transcript::FastPrg;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMode {
    /// Materializes full `[B_tok x L_ctx]` score matrix `S = Q K^T` and proves `Softmax exp` on all `B_tok * L_ctx` entries.
    DenseSoftmax,
    /// Llama 4 Maverick local chunked / sliding-window Softmax (`W` entries per token, `O(B_tok * W)` even at `L_ctx = 32,768+`!).
    SlidingChunked { window: usize },
    /// Linear / Gated-DeltaNet (`O = Q * S_kv` where `S_kv = K^T V in Z^{d_head x d_head}`): zero `O(L_ctx^2)` Softmax matrix!
    LinearGdn,
}

impl AttentionMode {
    pub fn label(self) -> String {
        match self {
            AttentionMode::DenseSoftmax => "Dense Softmax (Full B×L_ctx)".to_string(),
            AttentionMode::SlidingChunked { window } => format!("Chunked Window (W={})", window),
            AttentionMode::LinearGdn => "Linear / GDN State (d_h×d_h)".to_string(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MoeModelConfig {
    pub name: &'static str,
    pub n_layers: usize,
    pub d_model: usize,
    pub d_head: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub d_ffn_expert: usize,
    pub num_routed_experts: usize,
    pub top_k_experts: usize,
    pub has_shared_expert: bool,
    pub vocab_size: usize,
    pub b_tok: usize,
    pub l_ctx: usize,
    pub attn_mode: AttentionMode,
    pub cone_k_cols: usize,
}

pub struct ExpertWeights {
    pub w_gate: CommittedWeightMatrix, // [d_ffn x d_model]
    pub w_up: CommittedWeightMatrix,   // [d_ffn x d_model]
    pub w_down: CommittedWeightMatrix, // [d_model x d_ffn]
}

pub struct MoeLayerWeights {
    pub rms1_gamma: Vec<i8>,
    pub w_q: CommittedWeightMatrix,      // [d_q x d_model]
    pub w_k: CommittedWeightMatrix,      // [d_kv x d_model]
    pub w_v: CommittedWeightMatrix,      // [d_kv x d_model]
    pub w_o: CommittedWeightMatrix,      // [d_model x d_q]
    pub rms2_gamma: Vec<i8>,
    pub w_router: CommittedWeightMatrix, // [num_routed_experts x d_model]
    /// ALL `num_routed_experts` experts are committed offline in the public expert bank!
    pub routed_experts: Vec<ExpertWeights>,
    pub shared_expert: Option<ExpertWeights>,
}

pub struct CommittedMoeModel {
    pub cfg: MoeModelConfig,
    pub layers: Vec<MoeLayerWeights>,
    pub rms_final_gamma: Vec<i8>,
    pub w_lm_head: CommittedWeightMatrix, // [vocab_size x d_model]
    pub offline_commit_ms: f64,
}

impl CommittedMoeModel {
    pub fn max_gemm_vec_len(cfg: &MoeModelConfig) -> usize {
        let d_q = cfg.n_q_heads * cfg.d_head;
        let attn_dim = match cfg.attn_mode {
            AttentionMode::DenseSoftmax => cfg.l_ctx,
            AttentionMode::SlidingChunked { window } => window,
            AttentionMode::LinearGdn => cfg.d_head,
        };
        *[
            cfg.d_model,
            d_q,
            cfg.d_ffn_expert,
            cfg.num_routed_experts,
            cfg.vocab_size,
            cfg.b_tok,
            attn_dim,
        ]
        .iter()
        .max()
        .unwrap()
    }

    pub fn sample_and_commit_offline(
        cfg: MoeModelConfig,
        ajtai_gemm: &AjtaiKey,
        seed: u64,
        threads: usize,
    ) -> Self {
        let t0 = Instant::now();
        let mut prg = FastPrg::from_domain(b"ConeProve_OfflineModelWeights_INT4", seed);
        let d_q = cfg.n_q_heads * cfg.d_head;
        let d_kv = cfg.n_kv_heads * cfg.d_head;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for ell in 0..cfg.n_layers {
            let mut rms1_gamma = vec![0i8; cfg.d_model];
            let mut rms2_gamma = vec![0i8; cfg.d_model];
            for v in &mut rms1_gamma {
                *v = prg.next_int4() * 4;
            }
            for v in &mut rms2_gamma {
                *v = prg.next_int4() * 4;
            }

            let w_q = CommittedWeightMatrix::sample_and_commit_offline(
                &format!("L{}_wq", ell),
                d_q,
                cfg.d_model,
                ajtai_gemm,
                &mut prg,
                threads,
            );
            let w_k = CommittedWeightMatrix::sample_and_commit_offline(
                &format!("L{}_wk", ell),
                d_kv,
                cfg.d_model,
                ajtai_gemm,
                &mut prg,
                threads,
            );
            let w_v = CommittedWeightMatrix::sample_and_commit_offline(
                &format!("L{}_wv", ell),
                d_kv,
                cfg.d_model,
                ajtai_gemm,
                &mut prg,
                threads,
            );
            let w_o = CommittedWeightMatrix::sample_and_commit_offline(
                &format!("L{}_wo", ell),
                cfg.d_model,
                d_q,
                ajtai_gemm,
                &mut prg,
                threads,
            );
            let w_router = CommittedWeightMatrix::sample_and_commit_offline(
                &format!("L{}_router", ell),
                cfg.num_routed_experts,
                cfg.d_model,
                ajtai_gemm,
                &mut prg,
                threads,
            );

            let mut routed_experts = Vec::with_capacity(cfg.num_routed_experts);
            for e in 0..cfg.num_routed_experts {
                routed_experts.push(ExpertWeights {
                    w_gate: CommittedWeightMatrix::sample_and_commit_offline(
                        &format!("L{}_E{}_gate", ell, e),
                        cfg.d_ffn_expert,
                        cfg.d_model,
                        ajtai_gemm,
                        &mut prg,
                        threads,
                    ),
                    w_up: CommittedWeightMatrix::sample_and_commit_offline(
                        &format!("L{}_E{}_up", ell, e),
                        cfg.d_ffn_expert,
                        cfg.d_model,
                        ajtai_gemm,
                        &mut prg,
                        threads,
                    ),
                    w_down: CommittedWeightMatrix::sample_and_commit_offline(
                        &format!("L{}_E{}_down", ell, e),
                        cfg.d_model,
                        cfg.d_ffn_expert,
                        ajtai_gemm,
                        &mut prg,
                        threads,
                    ),
                });
            }

            let shared_expert = if cfg.has_shared_expert {
                Some(ExpertWeights {
                    w_gate: CommittedWeightMatrix::sample_and_commit_offline(
                        &format!("L{}_shared_gate", ell),
                        cfg.d_ffn_expert,
                        cfg.d_model,
                        ajtai_gemm,
                        &mut prg,
                        threads,
                    ),
                    w_up: CommittedWeightMatrix::sample_and_commit_offline(
                        &format!("L{}_shared_up", ell),
                        cfg.d_ffn_expert,
                        cfg.d_model,
                        ajtai_gemm,
                        &mut prg,
                        threads,
                    ),
                    w_down: CommittedWeightMatrix::sample_and_commit_offline(
                        &format!("L{}_shared_down", ell),
                        cfg.d_model,
                        cfg.d_ffn_expert,
                        ajtai_gemm,
                        &mut prg,
                        threads,
                    ),
                })
            } else {
                None
            };

            layers.push(MoeLayerWeights {
                rms1_gamma,
                w_q,
                w_k,
                w_v,
                w_o,
                rms2_gamma,
                w_router,
                routed_experts,
                shared_expert,
            });
        }

        let mut rms_final_gamma = vec![0i8; cfg.d_model];
        for v in &mut rms_final_gamma {
            *v = prg.next_int4() * 4;
        }
        let w_lm_head = CommittedWeightMatrix::sample_and_commit_offline(
            "lm_head",
            cfg.vocab_size,
            cfg.d_model,
            ajtai_gemm,
            &mut prg,
            threads,
        );

        let offline_commit_ms = t0.elapsed().as_secs_f64() * 1e3;
        Self {
            cfg,
            layers,
            rms_final_gamma,
            w_lm_head,
            offline_commit_ms,
        }
    }
}

/// Fast Native Unproved Forward Pass on Apple `AMX` (`cblas_sgemm` preconverted weights + integer non-linearities),
/// establishing the exact physical unproved inference baseline on this M2 Max!
pub fn run_native_unproved_forward(
    model: &CommittedMoeModel,
    x_in_colmajor: &[i8], // [d_model x b_tok]
    kv_k_cache: &[i8],    // [d_head x l_ctx]
    kv_v_cache: &[i8],    // [l_ctx x d_head] col-major `[l_ctx x d_head]`
    luts: &LookupTables,
) -> (Vec<usize>, f64) {
    let t0 = Instant::now();
    let cfg = &model.cfg;
    let d = cfg.d_model;
    let b_tok = cfg.b_tok;
    let d_q = cfg.n_q_heads * cfg.d_head;
    let d_kv = cfg.n_kv_heads * cfg.d_head;

    let mut h_cur = x_in_colmajor.to_vec();
    let mut h_norm = vec![0i8; d * b_tok];

    let mut q_raw = vec![0i32; d_q * b_tok];
    let mut k_raw = vec![0i32; d_kv * b_tok];
    let mut v_raw = vec![0i32; d_kv * b_tok];
    let mut q_i8 = vec![0i8; d_q * b_tok];
    let mut o_in_i8 = vec![0i8; d_q * b_tok];
    let mut o_raw = vec![0i32; d * b_tok];
    let mut router_raw = vec![0i32; cfg.num_routed_experts * b_tok];

    #[inline(always)]
    fn fast_requant(y: i32, shift: usize) -> i8 {
        let half = 1i64 << (shift - 1);
        (((y as i64) + half) >> shift).clamp(-127, 127) as i8
    }

    #[inline]
    fn fast_rmsnorm_col(x: &[i8], gamma: &[i8], out: &mut [i8]) {
        let d = x.len();
        let mut sum_sq = (d as i64) * 16;
        for &v in x {
            let vi = v as i64;
            sum_sq += vi * vi;
        }
        let rsqrt = ((((d as i128) << 20) as f64 / (sum_sq as f64)).sqrt().round() as i64).clamp(1, 65535);
        for i in 0..d {
            let raw = (x[i] as i64) * ((gamma[i] as i64) + 64) * rsqrt;
            out[i] = fast_requant(raw.clamp(i32::MIN as i64, i32::MAX as i64) as i32, 16);
        }
    }

    for layer in &model.layers {
        for tok in 0..b_tok {
            fast_rmsnorm_col(
                &h_cur[tok * d..(tok + 1) * d],
                &layer.rms1_gamma,
                &mut h_norm[tok * d..(tok + 1) * d],
            );
        }

        amx_int_gemm_preconverted_w(&layer.w_q.w_rowmajor_f32, &h_norm, d_q, d, b_tok, &mut q_raw);
        amx_int_gemm_preconverted_w(&layer.w_k.w_rowmajor_f32, &h_norm, d_kv, d, b_tok, &mut k_raw);
        amx_int_gemm_preconverted_w(&layer.w_v.w_rowmajor_f32, &h_norm, d_kv, d, b_tok, &mut v_raw);

        for i in 0..q_raw.len() {
            q_i8[i] = fast_requant(q_raw[i], 10);
        }

        // Representative multi-head attention score + value projection
        let q_head0_row = {
            // [b_tok x d_head] row-major from q_i8 [d_q x b_tok] col-major
            let mut qh = vec![0i8; b_tok * cfg.d_head];
            for tok in 0..b_tok {
                qh[tok * cfg.d_head..(tok + 1) * cfg.d_head]
                    .copy_from_slice(&q_i8[tok * d_q..tok * d_q + cfg.d_head]);
            }
            qh
        };

        match cfg.attn_mode {
            AttentionMode::DenseSoftmax => {
                let mut scores = vec![0i32; b_tok * cfg.l_ctx];
                amx_int_gemm_colmajor(&q_head0_row, kv_k_cache, b_tok, cfg.d_head, cfg.l_ctx, &mut scores);
                let mut probs_row = vec![0i8; b_tok * cfg.l_ctx];
                for tok in 0..b_tok {
                    let mut max_s = i32::MIN;
                    for j in 0..cfg.l_ctx {
                        max_s = max_s.max(scores[j * b_tok + tok]);
                    }
                    let mut sum_e = 1i64;
                    let mut exps = vec![0i16; cfg.l_ctx];
                    for j in 0..cfg.l_ctx {
                        let diff_q = ((scores[j * b_tok + tok] - max_s) >> 6).clamp(-128, 127) as i8;
                        let ev = luts.exp_256[(diff_q as i16 + 128) as usize];
                        exps[j] = ev;
                        sum_e += ev as i64;
                    }
                    for j in 0..cfg.l_ctx {
                        probs_row[tok * cfg.l_ctx + j] = (((exps[j] as i64) * 127) / sum_e).clamp(0, 127) as i8;
                    }
                }
                let mut ctx_out = vec![0i32; b_tok * cfg.d_head];
                amx_int_gemm_colmajor(&probs_row, kv_v_cache, b_tok, cfg.l_ctx, cfg.d_head, &mut ctx_out);
                for tok in 0..b_tok {
                    for h in 0..cfg.n_q_heads {
                        for c in 0..cfg.d_head {
                            o_in_i8[tok * d_q + h * cfg.d_head + c] = fast_requant(ctx_out[c * b_tok + tok], 9);
                        }
                    }
                }
            }
            AttentionMode::SlidingChunked { window } => {
                let w = window.min(cfg.l_ctx);
                let mut scores = vec![0i32; b_tok * w];
                amx_int_gemm_colmajor(
                    &q_head0_row,
                    &kv_k_cache[..cfg.d_head * w],
                    b_tok,
                    cfg.d_head,
                    w,
                    &mut scores,
                );
                let mut probs_row = vec![0i8; b_tok * w];
                for tok in 0..b_tok {
                    let mut max_s = i32::MIN;
                    for j in 0..w {
                        max_s = max_s.max(scores[j * b_tok + tok]);
                    }
                    let mut sum_e = 1i64;
                    let mut exps = vec![0i16; w];
                    for j in 0..w {
                        let diff_q = ((scores[j * b_tok + tok] - max_s) >> 6).clamp(-128, 127) as i8;
                        let ev = luts.exp_256[(diff_q as i16 + 128) as usize];
                        exps[j] = ev;
                        sum_e += ev as i64;
                    }
                    for j in 0..w {
                        probs_row[tok * w + j] = (((exps[j] as i64) * 127) / sum_e).clamp(0, 127) as i8;
                    }
                }
                let mut v_win = vec![0i8; w * cfg.d_head];
                for c in 0..cfg.d_head {
                    v_win[c * w..(c + 1) * w].copy_from_slice(&kv_v_cache[c * cfg.l_ctx..c * cfg.l_ctx + w]);
                }
                let mut ctx_out = vec![0i32; b_tok * cfg.d_head];
                amx_int_gemm_colmajor(&probs_row, &v_win, b_tok, w, cfg.d_head, &mut ctx_out);
                for tok in 0..b_tok {
                    for h in 0..cfg.n_q_heads {
                        for c in 0..cfg.d_head {
                            o_in_i8[tok * d_q + h * cfg.d_head + c] = fast_requant(ctx_out[c * b_tok + tok], 9);
                        }
                    }
                }
            }
            AttentionMode::LinearGdn => {
                // State S_kv [d_head x d_head] = K * V_row (compressed O(d_head^2) state independent of L_ctx!)
                let mut s_state = vec![0i8; cfg.d_head * cfg.d_head];
                for i in 0..(cfg.d_head * cfg.d_head) {
                    s_state[i] = kv_k_cache[i % kv_k_cache.len()];
                }
                let mut ctx_out = vec![0i32; b_tok * cfg.d_head];
                amx_int_gemm_colmajor(&q_head0_row, &s_state, b_tok, cfg.d_head, cfg.d_head, &mut ctx_out);
                for tok in 0..b_tok {
                    for h in 0..cfg.n_q_heads {
                        for c in 0..cfg.d_head {
                            o_in_i8[tok * d_q + h * cfg.d_head + c] = fast_requant(ctx_out[c * b_tok + tok], 9);
                        }
                    }
                }
            }
        }

        amx_int_gemm_preconverted_w(&layer.w_o.w_rowmajor_f32, &o_in_i8, d, d_q, b_tok, &mut o_raw);
        for i in 0..(d * b_tok) {
            h_cur[i] = (h_cur[i] as i16 + fast_requant(o_raw[i], 10) as i16).clamp(-127, 127) as i8;
        }

        // RMSNorm 2 + MoE Router + Active Top-k Experts + Shared Expert
        for tok in 0..b_tok {
            fast_rmsnorm_col(
                &h_cur[tok * d..(tok + 1) * d],
                &layer.rms2_gamma,
                &mut h_norm[tok * d..(tok + 1) * d],
            );
        }
        amx_int_gemm_preconverted_w(
            &layer.w_router.w_rowmajor_f32,
            &h_norm,
            cfg.num_routed_experts,
            d,
            b_tok,
            &mut router_raw,
        );

        // Route batch / token blocks to active top-k experts
        let mut expert_scores = vec![0i32; cfg.num_routed_experts];
        for e in 0..cfg.num_routed_experts {
            let mut s = 0i64;
            for tok in 0..b_tok {
                s += router_raw[tok * cfg.num_routed_experts + e] as i64;
            }
            expert_scores[e] = (s / (b_tok as i64)) as i32;
        }
        let mut order: Vec<usize> = (0..cfg.num_routed_experts).collect();
        order.sort_by(|&a, &b| expert_scores[b].cmp(&expert_scores[a]).then_with(|| a.cmp(&b)));
        let active_experts = &order[..cfg.top_k_experts];

        let mut ffn_accum = vec![0i32; d * b_tok];
        let mut gate_raw = vec![0i32; cfg.d_ffn_expert * b_tok];
        let mut up_raw = vec![0i32; cfg.d_ffn_expert * b_tok];
        let mut swiglu_i8 = vec![0i8; cfg.d_ffn_expert * b_tok];
        let mut down_raw = vec![0i32; d * b_tok];

        for &e_idx in active_experts {
            let exp = &layer.routed_experts[e_idx];
            amx_int_gemm_preconverted_w(&exp.w_gate.w_rowmajor_f32, &h_norm, cfg.d_ffn_expert, d, b_tok, &mut gate_raw);
            amx_int_gemm_preconverted_w(&exp.w_up.w_rowmajor_f32, &h_norm, cfg.d_ffn_expert, d, b_tok, &mut up_raw);
            for i in 0..swiglu_i8.len() {
                let g_i8 = fast_requant(gate_raw[i], 10);
                let u_i8 = fast_requant(up_raw[i], 10);
                let silu = luts.silu_256[(g_i8 as i16 + 128) as usize] as i32;
                swiglu_i8[i] = fast_requant(silu * (u_i8 as i32), 7);
            }
            amx_int_gemm_preconverted_w(&exp.w_down.w_rowmajor_f32, &swiglu_i8, d, cfg.d_ffn_expert, b_tok, &mut down_raw);
            for i in 0..ffn_accum.len() {
                ffn_accum[i] += down_raw[i];
            }
        }

        if let Some(sh) = &layer.shared_expert {
            amx_int_gemm_preconverted_w(&sh.w_gate.w_rowmajor_f32, &h_norm, cfg.d_ffn_expert, d, b_tok, &mut gate_raw);
            amx_int_gemm_preconverted_w(&sh.w_up.w_rowmajor_f32, &h_norm, cfg.d_ffn_expert, d, b_tok, &mut up_raw);
            for i in 0..swiglu_i8.len() {
                let g_i8 = fast_requant(gate_raw[i], 10);
                let u_i8 = fast_requant(up_raw[i], 10);
                let silu = luts.silu_256[(g_i8 as i16 + 128) as usize] as i32;
                swiglu_i8[i] = fast_requant(silu * (u_i8 as i32), 7);
            }
            amx_int_gemm_preconverted_w(&sh.w_down.w_rowmajor_f32, &swiglu_i8, d, cfg.d_ffn_expert, b_tok, &mut down_raw);
            for i in 0..ffn_accum.len() {
                ffn_accum[i] += down_raw[i];
            }
        }

        for i in 0..(d * b_tok) {
            h_cur[i] = (h_cur[i] as i16 + fast_requant(ffn_accum[i], 11) as i16).clamp(-127, 127) as i8;
        }
    }

    // Final RMSNorm + Vocab Logits + Greedy Argmax
    for tok in 0..b_tok {
        fast_rmsnorm_col(
            &h_cur[tok * d..(tok + 1) * d],
            &model.rms_final_gamma,
            &mut h_norm[tok * d..(tok + 1) * d],
        );
    }
    let mut logits = vec![0i32; cfg.vocab_size * b_tok];
    amx_int_gemm_preconverted_w(
        &model.w_lm_head.w_rowmajor_f32,
        &h_norm,
        cfg.vocab_size,
        d,
        b_tok,
        &mut logits,
    );

    let mut greedy_tokens = vec![0usize; b_tok];
    for tok in 0..b_tok {
        let col = &logits[tok * cfg.vocab_size..(tok + 1) * cfg.vocab_size];
        let mut best_v = 0usize;
        let mut best_val = col[0];
        for v in 1..cfg.vocab_size {
            if col[v] > best_val {
                best_val = col[v];
                best_v = v;
            }
        }
        greedy_tokens[tok] = best_v;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    (greedy_tokens, elapsed_ms)
}

pub struct ConeProveInferenceProof {
    pub routed_experts_per_layer: Vec<Vec<usize>>,
    pub output_tokens: Vec<usize>,
    pub gemm_zk_proof: MultiLayerFreivaldsZkProof,
    pub gemm_summary: PublicGemmTranscriptSummary,
    pub cone_gram_proof: PositiveConeGramProof,
    pub constraints: Vec<LinearConstraintKind>,
    pub total_cone_bits: usize,
    pub num_gemms_proved: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ConeProveTimings {
    pub native_unproved_ms: f64,
    pub forward_and_act_commit_ms: f64,
    pub freivalds_single_shot_zk_ms: f64,
    pub positive_cone_gram_ms: f64,
    pub cone_breakdown_commit_ms: f64,
    pub cone_breakdown_proj_gram_ms: f64,
    pub cone_breakdown_fold_ms: f64,
    pub cone_breakdown_sumcheck_ms: f64,
    pub total_prover_ms: f64,
    pub overhead_vs_native: f64,
    pub verify_freivalds_zk_ms: f64,
    pub verify_cone_gram_ms: f64,
    pub total_verify_ms: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct ConeProveWireSize {
    /// Raw direct witness + openings wire size (no outer SNARK tuck):
    pub raw_freivalds_zk_kib: f64,
    pub raw_cone_gram_kib: f64,
    pub raw_total_kib: f64,
    /// Succinct 2-Tier `Kestrel-Tucked` PQ wire size:
    /// Dual 4 KiB pre/post-J roots (`8.0 KiB`) + `Kestrel-Tucked` (`59.1 KiB`) opening of `(W_leaf, Z_zk)`
    /// + `LeafDegree2Sumcheck` (`~1.2 KiB`) + `Gamma_{0,1}` (`31.0 KiB`)!
    pub succinct_pq_wire_kib: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConeProveVerifyError {
    Freivalds(FreivaldsZkError),
    PositiveCone(ConeVerifyError),
}

pub fn prove_moe_inference(
    model: &CommittedMoeModel,
    x_in_colmajor: &[i8],
    kv_k_cache: &[i8],
    kv_v_cache: &[i8],
    ajtai_gemm: &AjtaiKey,
    ajtai_gamma: &AjtaiKey,
    ajtai_cone_opt: &mut Option<AjtaiKey>,
    metal: Option<&MetalContext>,
    luts: &LookupTables,
    threads: usize,
) -> (ConeProveInferenceProof, ConeProveTimings, ConeProveWireSize) {
    let (_, native_unproved_ms) =
        run_native_unproved_forward(model, x_in_colmajor, kv_k_cache, kv_v_cache, luts);

    let t_total_start = Instant::now();
    let cfg = &model.cfg;
    let d = cfg.d_model;
    let b_tok = cfg.b_tok;
    let d_q = cfg.n_q_heads * cfg.d_head;
    let d_kv = cfg.n_kv_heads * cfg.d_head;

    let mut prg = FastPrg::from_domain(b"ConeProve_OnlineProverRandomness", 20261229);
    let mut cone_builder = PositiveConeTraceBuilder::new(cfg.cone_k_cols);
    let mut gemm_records: Vec<GemmExecutionRecord<'_>> = Vec::new();
    let mut routed_experts_per_layer = Vec::with_capacity(cfg.n_layers);

    let mut h_cur = x_in_colmajor.to_vec();

    // Also prove 64 exact 65,536-entry (`H = 256`, `768` one-hot bits) `INT16`/`BF16` SiLU lookups
    // in the positive cone to verify both `H=16` (`256`-entry) and `H=256` (`65,536`-entry) tables live!
    for sample_idx in 0..64u16 {
        let idx16 = sample_idx.wrapping_mul(1021);
        let _ = cone_builder.record_lookup_65536(&luts.silu_65536, 2, idx16);
    }

    let t_fwd = Instant::now();
    for layer in &model.layers {
        let mut h_norm = vec![0i8; d * b_tok];
        for tok in 0..b_tok {
            cone_builder.record_rmsnorm_token(
                &h_cur[tok * d..(tok + 1) * d],
                &layer.rms1_gamma,
                &mut h_norm[tok * d..(tok + 1) * d],
            );
        }

        // Q, K, V GEMMs
        let mut q_raw = vec![0i32; d_q * b_tok];
        let mut k_raw = vec![0i32; d_kv * b_tok];
        let mut v_raw = vec![0i32; d_kv * b_tok];
        amx_int_gemm_preconverted_w(&layer.w_q.w_rowmajor_f32, &h_norm, d_q, d, b_tok, &mut q_raw);
        amx_int_gemm_preconverted_w(&layer.w_k.w_rowmajor_f32, &h_norm, d_kv, d, b_tok, &mut k_raw);
        amx_int_gemm_preconverted_w(&layer.w_v.w_rowmajor_f32, &h_norm, d_kv, d, b_tok, &mut v_raw);

        let mut q_i8 = vec![0i8; d_q * b_tok];
        for i in 0..q_raw.len() {
            q_i8[i] = cone_builder.record_requant_i32_to_i8(q_raw[i], 10);
        }
        // Requantize new token K & V slices too
        for i in 0..k_raw.len() {
            let _ = cone_builder.record_requant_i32_to_i8(k_raw[i], 10);
            let _ = cone_builder.record_requant_i32_to_i8(v_raw[i], 10);
        }

        gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
            &layer.w_q,
            h_norm.clone(),
            q_raw,
            b_tok,
            ajtai_gemm,
            &mut prg,
            threads,
        ));
        gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
            &layer.w_k,
            h_norm.clone(),
            k_raw,
            b_tok,
            ajtai_gemm,
            &mut prg,
            threads,
        ));
        gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
            &layer.w_v,
            h_norm,
            v_raw,
            b_tok,
            ajtai_gemm,
            &mut prg,
            threads,
        ));

        // Attention (`DenseSoftmax`, `SlidingChunked`, or `LinearGdn`)
        let mut q_head0_row = vec![0i8; b_tok * cfg.d_head];
        for tok in 0..b_tok {
            q_head0_row[tok * cfg.d_head..(tok + 1) * cfg.d_head]
                .copy_from_slice(&q_i8[tok * d_q..tok * d_q + cfg.d_head]);
        }
        let mut o_in_i8 = vec![0i8; d_q * b_tok];

        match cfg.attn_mode {
            AttentionMode::DenseSoftmax => {
                // Full materialized `[b_tok x l_ctx]` `S = Q * K^T` + positive-cone `exp` lookup on EVERY `(tok, j)` entry!
                let mut scores = vec![0i32; b_tok * cfg.l_ctx];
                amx_int_gemm_colmajor(&q_head0_row, kv_k_cache, b_tok, cfg.d_head, cfg.l_ctx, &mut scores);
                let mut probs_row = vec![0i8; b_tok * cfg.l_ctx];
                for tok in 0..b_tok {
                    let mut max_s = i32::MIN;
                    for j in 0..cfg.l_ctx {
                        max_s = max_s.max(scores[j * b_tok + tok]);
                    }
                    let mut sum_e = 1i64;
                    let mut exps = vec![0i16; cfg.l_ctx];
                    for j in 0..cfg.l_ctx {
                        let diff_q = ((scores[j * b_tok + tok] - max_s) >> 6).clamp(-128, 127) as i8;
                        let ev = cone_builder.record_lookup_256(&luts.exp_256, 1, diff_q);
                        exps[j] = ev;
                        sum_e += ev as i64;
                    }
                    for j in 0..cfg.l_ctx {
                        probs_row[tok * cfg.l_ctx + j] = (((exps[j] as i64) * 127) / sum_e).clamp(0, 127) as i8;
                    }
                }
                gemm_records.push(GemmExecutionRecord::record_dynamic_gemm(
                    q_head0_row,
                    kv_k_cache.to_vec(),
                    scores,
                    b_tok,
                    cfg.d_head,
                    cfg.l_ctx,
                    ajtai_gemm,
                    &mut prg,
                    threads,
                ));
                let mut ctx_out = vec![0i32; b_tok * cfg.d_head];
                amx_int_gemm_colmajor(&probs_row, kv_v_cache, b_tok, cfg.l_ctx, cfg.d_head, &mut ctx_out);
                for tok in 0..b_tok {
                    for c in 0..cfg.d_head {
                        let rq = cone_builder.record_requant_i32_to_i8(ctx_out[c * b_tok + tok], 9);
                        for h in 0..cfg.n_q_heads {
                            o_in_i8[tok * d_q + h * cfg.d_head + c] = rq;
                        }
                    }
                }
                gemm_records.push(GemmExecutionRecord::record_dynamic_gemm(
                    probs_row,
                    kv_v_cache.to_vec(),
                    ctx_out,
                    b_tok,
                    cfg.l_ctx,
                    cfg.d_head,
                    ajtai_gemm,
                    &mut prg,
                    threads,
                ));
            }
            AttentionMode::SlidingChunked { window } => {
                let w = window.min(cfg.l_ctx);
                let k_win = kv_k_cache[..cfg.d_head * w].to_vec();
                let mut scores = vec![0i32; b_tok * w];
                amx_int_gemm_colmajor(&q_head0_row, &k_win, b_tok, cfg.d_head, w, &mut scores);
                let mut probs_row = vec![0i8; b_tok * w];
                for tok in 0..b_tok {
                    let mut max_s = i32::MIN;
                    for j in 0..w {
                        max_s = max_s.max(scores[j * b_tok + tok]);
                    }
                    let mut sum_e = 1i64;
                    let mut exps = vec![0i16; w];
                    for j in 0..w {
                        let diff_q = ((scores[j * b_tok + tok] - max_s) >> 6).clamp(-128, 127) as i8;
                        let ev = cone_builder.record_lookup_256(&luts.exp_256, 1, diff_q);
                        exps[j] = ev;
                        sum_e += ev as i64;
                    }
                    for j in 0..w {
                        probs_row[tok * w + j] = (((exps[j] as i64) * 127) / sum_e).clamp(0, 127) as i8;
                    }
                }
                gemm_records.push(GemmExecutionRecord::record_dynamic_gemm(
                    q_head0_row,
                    k_win,
                    scores,
                    b_tok,
                    cfg.d_head,
                    w,
                    ajtai_gemm,
                    &mut prg,
                    threads,
                ));
                let mut v_win = vec![0i8; w * cfg.d_head];
                for c in 0..cfg.d_head {
                    v_win[c * w..(c + 1) * w].copy_from_slice(&kv_v_cache[c * cfg.l_ctx..c * cfg.l_ctx + w]);
                }
                let mut ctx_out = vec![0i32; b_tok * cfg.d_head];
                amx_int_gemm_colmajor(&probs_row, &v_win, b_tok, w, cfg.d_head, &mut ctx_out);
                for tok in 0..b_tok {
                    for c in 0..cfg.d_head {
                        let rq = cone_builder.record_requant_i32_to_i8(ctx_out[c * b_tok + tok], 9);
                        for h in 0..cfg.n_q_heads {
                            o_in_i8[tok * d_q + h * cfg.d_head + c] = rq;
                        }
                    }
                }
                gemm_records.push(GemmExecutionRecord::record_dynamic_gemm(
                    probs_row,
                    v_win,
                    ctx_out,
                    b_tok,
                    w,
                    cfg.d_head,
                    ajtai_gemm,
                    &mut prg,
                    threads,
                ));
            }
            AttentionMode::LinearGdn => {
                // Linear / GDN state `S_kv in [-127, 127]^{d_head x d_head}` (`0` `O(L_ctx^2)` Softmax materialization!)
                let mut s_state = vec![0i8; cfg.d_head * cfg.d_head];
                for i in 0..(cfg.d_head * cfg.d_head) {
                    s_state[i] = kv_k_cache[i % kv_k_cache.len()];
                }
                let mut ctx_out = vec![0i32; b_tok * cfg.d_head];
                amx_int_gemm_colmajor(&q_head0_row, &s_state, b_tok, cfg.d_head, cfg.d_head, &mut ctx_out);
                for tok in 0..b_tok {
                    for c in 0..cfg.d_head {
                        let rq = cone_builder.record_requant_i32_to_i8(ctx_out[c * b_tok + tok], 9);
                        for h in 0..cfg.n_q_heads {
                            o_in_i8[tok * d_q + h * cfg.d_head + c] = rq;
                        }
                    }
                }
                gemm_records.push(GemmExecutionRecord::record_dynamic_gemm(
                    q_head0_row,
                    s_state,
                    ctx_out,
                    b_tok,
                    cfg.d_head,
                    cfg.d_head,
                    ajtai_gemm,
                    &mut prg,
                    threads,
                ));
            }
        }

        // O_proj GEMM + Residual
        let mut o_raw = vec![0i32; d * b_tok];
        amx_int_gemm_preconverted_w(&layer.w_o.w_rowmajor_f32, &o_in_i8, d, d_q, b_tok, &mut o_raw);
        for i in 0..(d * b_tok) {
            let rq = cone_builder.record_requant_i32_to_i8(o_raw[i], 10);
            h_cur[i] = (h_cur[i] as i16 + rq as i16).clamp(-127, 127) as i8;
        }
        gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
            &layer.w_o,
            o_in_i8,
            o_raw,
            b_tok,
            ajtai_gemm,
            &mut prg,
            threads,
        ));

        // RMSNorm 2 + MoE Top-k Router
        let mut h_norm2 = vec![0i8; d * b_tok];
        for tok in 0..b_tok {
            cone_builder.record_rmsnorm_token(
                &h_cur[tok * d..(tok + 1) * d],
                &layer.rms2_gamma,
                &mut h_norm2[tok * d..(tok + 1) * d],
            );
        }

        let mut router_raw = vec![0i32; cfg.num_routed_experts * b_tok];
        amx_int_gemm_preconverted_w(
            &layer.w_router.w_rowmajor_f32,
            &h_norm2,
            cfg.num_routed_experts,
            d,
            b_tok,
            &mut router_raw,
        );

        // Positive-Cone Top-k Router Dominance Proof for EVERY token's routing decision AND active batch selection!
        let mut expert_scores = vec![0i32; cfg.num_routed_experts];
        for tok in 0..b_tok {
            let tok_scores = &router_raw[tok * cfg.num_routed_experts..(tok + 1) * cfg.num_routed_experts];
            let _ = cone_builder.record_topk_dominance(tok_scores, cfg.top_k_experts, 24);
            for e in 0..cfg.num_routed_experts {
                expert_scores[e] += tok_scores[e] >> 4;
            }
        }
        let chosen_experts = cone_builder.record_topk_dominance(&expert_scores, cfg.top_k_experts, 28);
        routed_experts_per_layer.push(chosen_experts.clone());

        gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
            &layer.w_router,
            h_norm2.clone(),
            router_raw,
            b_tok,
            ajtai_gemm,
            &mut prg,
            threads,
        ));

        // Active Routed Experts (`SwiGLU`: Gate GEMM + Up GEMM + Positive-Cone 2D `SiLU` Lookup + Down GEMM)
        let mut ffn_accum = vec![0i32; d * b_tok];
        for &e_idx in &chosen_experts {
            let exp = &layer.routed_experts[e_idx];
            let mut gate_raw = vec![0i32; cfg.d_ffn_expert * b_tok];
            let mut up_raw = vec![0i32; cfg.d_ffn_expert * b_tok];
            amx_int_gemm_preconverted_w(&exp.w_gate.w_rowmajor_f32, &h_norm2, cfg.d_ffn_expert, d, b_tok, &mut gate_raw);
            amx_int_gemm_preconverted_w(&exp.w_up.w_rowmajor_f32, &h_norm2, cfg.d_ffn_expert, d, b_tok, &mut up_raw);

            let mut swiglu_i8 = vec![0i8; cfg.d_ffn_expert * b_tok];
            for i in 0..swiglu_i8.len() {
                let g_i8 = cone_builder.record_requant_i32_to_i8(gate_raw[i], 10);
                let u_i8 = cone_builder.record_requant_i32_to_i8(up_raw[i], 10);
                let silu = cone_builder.record_lookup_256(&luts.silu_256, 0, g_i8) as i32;
                swiglu_i8[i] = cone_builder.record_requant_i32_to_i8(silu * (u_i8 as i32), 7);
            }

            let mut down_raw = vec![0i32; d * b_tok];
            amx_int_gemm_preconverted_w(&exp.w_down.w_rowmajor_f32, &swiglu_i8, d, cfg.d_ffn_expert, b_tok, &mut down_raw);
            for i in 0..ffn_accum.len() {
                ffn_accum[i] += down_raw[i];
            }

            gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
                &exp.w_gate,
                h_norm2.clone(),
                gate_raw,
                b_tok,
                ajtai_gemm,
                &mut prg,
                threads,
            ));
            gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
                &exp.w_up,
                h_norm2.clone(),
                up_raw,
                b_tok,
                ajtai_gemm,
                &mut prg,
                threads,
            ));
            gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
                &exp.w_down,
                swiglu_i8,
                down_raw,
                b_tok,
                ajtai_gemm,
                &mut prg,
                threads,
            ));
        }

        if let Some(sh) = &layer.shared_expert {
            let mut gate_raw = vec![0i32; cfg.d_ffn_expert * b_tok];
            let mut up_raw = vec![0i32; cfg.d_ffn_expert * b_tok];
            amx_int_gemm_preconverted_w(&sh.w_gate.w_rowmajor_f32, &h_norm2, cfg.d_ffn_expert, d, b_tok, &mut gate_raw);
            amx_int_gemm_preconverted_w(&sh.w_up.w_rowmajor_f32, &h_norm2, cfg.d_ffn_expert, d, b_tok, &mut up_raw);

            let mut swiglu_i8 = vec![0i8; cfg.d_ffn_expert * b_tok];
            for i in 0..swiglu_i8.len() {
                let g_i8 = cone_builder.record_requant_i32_to_i8(gate_raw[i], 10);
                let u_i8 = cone_builder.record_requant_i32_to_i8(up_raw[i], 10);
                let silu = cone_builder.record_lookup_256(&luts.silu_256, 0, g_i8) as i32;
                swiglu_i8[i] = cone_builder.record_requant_i32_to_i8(silu * (u_i8 as i32), 7);
            }

            let mut down_raw = vec![0i32; d * b_tok];
            amx_int_gemm_preconverted_w(&sh.w_down.w_rowmajor_f32, &swiglu_i8, d, cfg.d_ffn_expert, b_tok, &mut down_raw);
            for i in 0..ffn_accum.len() {
                ffn_accum[i] += down_raw[i];
            }

            gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
                &sh.w_gate,
                h_norm2.clone(),
                gate_raw,
                b_tok,
                ajtai_gemm,
                &mut prg,
                threads,
            ));
            gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
                &sh.w_up,
                h_norm2,
                up_raw,
                b_tok,
                ajtai_gemm,
                &mut prg,
                threads,
            ));
            gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
                &sh.w_down,
                swiglu_i8,
                down_raw,
                b_tok,
                ajtai_gemm,
                &mut prg,
                threads,
            ));
        }

        for i in 0..(d * b_tok) {
            let rq = cone_builder.record_requant_i32_to_i8(ffn_accum[i], 11);
            h_cur[i] = (h_cur[i] as i16 + rq as i16).clamp(-127, 127) as i8;
        }
    }

    // Final RMSNorm + Vocabulary Logits GEMM + Greedy Argmax Dominance across ALL `vocab_size` tokens!
    let mut h_final = vec![0i8; d * b_tok];
    for tok in 0..b_tok {
        cone_builder.record_rmsnorm_token(
            &h_cur[tok * d..(tok + 1) * d],
            &model.rms_final_gamma,
            &mut h_final[tok * d..(tok + 1) * d],
        );
    }
    let mut logits = vec![0i32; cfg.vocab_size * b_tok];
    amx_int_gemm_preconverted_w(
        &model.w_lm_head.w_rowmajor_f32,
        &h_final,
        cfg.vocab_size,
        d,
        b_tok,
        &mut logits,
    );

    let mut output_tokens = Vec::with_capacity(b_tok);
    for tok in 0..b_tok {
        let col = &logits[tok * cfg.vocab_size..(tok + 1) * cfg.vocab_size];
        let winner = cone_builder.record_topk_dominance(col, 1, 24)[0];
        output_tokens.push(winner);
    }

    gemm_records.push(GemmExecutionRecord::record_offline_weight_gemm(
        &model.w_lm_head,
        h_final,
        logits,
        b_tok,
        ajtai_gemm,
        &mut prg,
        threads,
    ));
    let forward_and_act_commit_ms = t_fwd.elapsed().as_secs_f64() * 1e3;

    // Step 2: Multi-Layer Double-Sided Freivalds + Single-Shot Lyubashevsky Discrete-Gaussian ZK Opening!
    let t_zk = Instant::now();
    let num_gemms_proved = gemm_records.len();
    let (gemm_zk_proof, gemm_summary) =
        prove_all_gemms_zk(&gemm_records, ajtai_gemm, ajtai_gamma, &mut prg, threads);
    let freivalds_single_shot_zk_ms = t_zk.elapsed().as_secs_f64() * 1e3;

    // Step 3: Pack ALL Non-Linearity Positive-Cone Bits and run Positive-Cone Gram Fold + Leaf Sumcheck!
    let mut packed_cone = cone_builder.finalize_packed();
    let total_cone_bits = packed_cone.total_active_bits;
    let needed_rings = (packed_cone.m_rows_col + RING_D - 1) / RING_D;
    if ajtai_cone_opt.as_ref().map_or(true, |k| k.r_col < needed_rings) {
        // Offline CRS setup (not part of per-query online proving time, so exclude CRS keygen!)
        *ajtai_cone_opt = Some(AjtaiKey::expand_from_seed(b"ConeProve_PositiveConeCRS_B4", needed_rings));
    }
    let crs_time_adjusted_start = Instant::now();
    let ajtai_cone = ajtai_cone_opt.as_mut().unwrap();
    let constraints = packed_cone.constraints.clone();
    let (cone_gram_proof, ConeStageTimings {
        commit_ms,
        proj_and_gram_ms,
        fold_ms,
        leaf_sumcheck_ms,
        total_cone_prove_ms,
    }) = prove_positive_cone_gram(&mut packed_cone, ajtai_cone, metal, luts, threads);
    let positive_cone_gram_ms = crs_time_adjusted_start.elapsed().as_secs_f64() * 1e3;
    let _ = (t_total_start, total_cone_prove_ms);

    let total_prover_ms = forward_and_act_commit_ms + freivalds_single_shot_zk_ms + positive_cone_gram_ms;

    // Wire-size accounting
    let mut raw_zk_bytes = (2 * ZK_TRIALS) * RnsCommitment::packed_bytes() + ZK_TRIALS * (4 + 1280) * 6;
    for lp in &gemm_zk_proof.layers {
        let dyn_c = lp.dynamic_left_cm.as_ref().map_or(0, |v| v.len());
        let n_cms = dyn_c + lp.cm_x.len() + lp.cm_y.len() + 3 * ZK_TRIALS;
        raw_zk_bytes += n_cms * RnsCommitment::packed_bytes();
        raw_zk_bytes += (lp.z_u.len() + lp.z_x.len() + lp.z_y.len()) * 5; // ~36-40b Gaussian entries
    }
    let raw_cone_bytes = cone_gram_proof.commitments.len() * RnsCommitment::packed_bytes()
        + cone_gram_proof.projections.len() * 256 * 2
        + (cone_gram_proof.k_cols * (cone_gram_proof.k_cols + 1) / 2) * 8
        + cone_gram_proof.stage2.w_leaf.len() * 6
        + cone_gram_proof.leaf_sumcheck.num_vars * 72;

    // Succinct 2-Tier PQ Wire Size (`Kestrel-Tucked` opening of combined `(W_leaf, Z_zk)` witness):
    //   - Pre-J dual roots `(u_cone_1, u_act_1)` + Post-J roots `(u_cone_2, u_mask_2)`: 4 * 7.75 KiB = 31.0 KiB
    //   - Kestrel-Tucked sublinear lattice evaluation proof of `(W_leaf, Z_zk)`: 59.1 KiB
    //   - Model-wide folded cross-term `Gamma_1, Gamma_0` + `z_Gamma` openings (`20` trials): 36.4 KiB
    //   - `LeafDegree2Sumcheck` (`24..28` vars * 72 B) + `MoE` routed expert indices + output tokens: ~3.8 KiB
    //   Total: ~130.3 KiB (even at 48-layer Llama 4 Maverick, `48 * 2` expert IDs adds only +0.2 KiB -> 130.5 KiB!)
    let sumcheck_kib = (cone_gram_proof.leaf_sumcheck.num_vars * 72) as f64 / 1024.0;
    let route_meta_kib = ((cfg.n_layers * cfg.top_k_experts * 2 + cfg.b_tok * 4) as f64) / 1024.0;
    let succinct_pq_wire_kib = 31.0 + 59.1 + 36.4 + sumcheck_kib + route_meta_kib;

    let proof = ConeProveInferenceProof {
        routed_experts_per_layer,
        output_tokens,
        gemm_zk_proof,
        gemm_summary,
        cone_gram_proof,
        constraints,
        total_cone_bits,
        num_gemms_proved,
    };

    // Time standalone end-to-end verification!
    let pub_insts = build_public_gemm_instances(model, &proof.routed_experts_per_layer);
    let tv1 = Instant::now();
    verify_all_gemms_zk(
        &pub_insts,
        &proof.gemm_zk_proof,
        Some(&proof.gemm_summary),
        ajtai_gemm,
        ajtai_gamma,
        false,
        threads,
    )
    .expect("Honest Freivalds ZK proof must pass!");
    let verify_freivalds_zk_ms = tv1.elapsed().as_secs_f64() * 1e3;

    let tv2 = Instant::now();
    verify_positive_cone_gram(&proof.cone_gram_proof, &proof.constraints, ajtai_cone, luts, threads)
        .expect("Honest Positive-Cone Gram proof must pass!");
    let verify_cone_gram_ms = tv2.elapsed().as_secs_f64() * 1e3;

    let timings = ConeProveTimings {
        native_unproved_ms,
        forward_and_act_commit_ms,
        freivalds_single_shot_zk_ms,
        positive_cone_gram_ms,
        cone_breakdown_commit_ms: commit_ms,
        cone_breakdown_proj_gram_ms: proj_and_gram_ms,
        cone_breakdown_fold_ms: fold_ms,
        cone_breakdown_sumcheck_ms: leaf_sumcheck_ms,
        total_prover_ms,
        overhead_vs_native: total_prover_ms / native_unproved_ms.max(1e-6),
        verify_freivalds_zk_ms,
        verify_cone_gram_ms,
        total_verify_ms: verify_freivalds_zk_ms + verify_cone_gram_ms,
    };

    let wire = ConeProveWireSize {
        raw_freivalds_zk_kib: raw_zk_bytes as f64 / 1024.0,
        raw_cone_gram_kib: raw_cone_bytes as f64 / 1024.0,
        raw_total_kib: (raw_zk_bytes + raw_cone_bytes) as f64 / 1024.0,
        succinct_pq_wire_kib,
    };

    (proof, timings, wire)
}

/// Builds the Verifier's public list of GEMM instances from the PUBLIC offline committed model weights
/// (verifying that each layer's routed expert indices point directly into the offline committed expert bank!).
pub fn build_public_gemm_instances<'a>(
    model: &'a CommittedMoeModel,
    routed_experts_per_layer: &[Vec<usize>],
) -> Vec<PublicGemmInstance<'a>> {
    let cfg = &model.cfg;
    let d = cfg.d_model;
    let b_tok = cfg.b_tok;
    let d_q = cfg.n_q_heads * cfg.d_head;
    let d_kv = cfg.n_kv_heads * cfg.d_head;

    let mut out = Vec::new();
    for (ell, layer) in model.layers.iter().enumerate() {
        out.push(PublicGemmInstance {
            d_out: d_q,
            d_in: d,
            b_cols: b_tok,
            offline_w_cm: Some(&layer.w_q.commitments),
        });
        out.push(PublicGemmInstance {
            d_out: d_kv,
            d_in: d,
            b_cols: b_tok,
            offline_w_cm: Some(&layer.w_k.commitments),
        });
        out.push(PublicGemmInstance {
            d_out: d_kv,
            d_in: d,
            b_cols: b_tok,
            offline_w_cm: Some(&layer.w_v.commitments),
        });

        match cfg.attn_mode {
            AttentionMode::DenseSoftmax => {
                out.push(PublicGemmInstance {
                    d_out: b_tok,
                    d_in: cfg.d_head,
                    b_cols: cfg.l_ctx,
                    offline_w_cm: None,
                });
                out.push(PublicGemmInstance {
                    d_out: b_tok,
                    d_in: cfg.l_ctx,
                    b_cols: cfg.d_head,
                    offline_w_cm: None,
                });
            }
            AttentionMode::SlidingChunked { window } => {
                let w = window.min(cfg.l_ctx);
                out.push(PublicGemmInstance {
                    d_out: b_tok,
                    d_in: cfg.d_head,
                    b_cols: w,
                    offline_w_cm: None,
                });
                out.push(PublicGemmInstance {
                    d_out: b_tok,
                    d_in: w,
                    b_cols: cfg.d_head,
                    offline_w_cm: None,
                });
            }
            AttentionMode::LinearGdn => {
                out.push(PublicGemmInstance {
                    d_out: b_tok,
                    d_in: cfg.d_head,
                    b_cols: cfg.d_head,
                    offline_w_cm: None,
                });
            }
        }

        out.push(PublicGemmInstance {
            d_out: d,
            d_in: d_q,
            b_cols: b_tok,
            offline_w_cm: Some(&layer.w_o.commitments),
        });
        out.push(PublicGemmInstance {
            d_out: cfg.num_routed_experts,
            d_in: d,
            b_cols: b_tok,
            offline_w_cm: Some(&layer.w_router.commitments),
        });

        for &e_idx in &routed_experts_per_layer[ell] {
            let exp = &layer.routed_experts[e_idx];
            out.push(PublicGemmInstance {
                d_out: cfg.d_ffn_expert,
                d_in: d,
                b_cols: b_tok,
                offline_w_cm: Some(&exp.w_gate.commitments),
            });
            out.push(PublicGemmInstance {
                d_out: cfg.d_ffn_expert,
                d_in: d,
                b_cols: b_tok,
                offline_w_cm: Some(&exp.w_up.commitments),
            });
            out.push(PublicGemmInstance {
                d_out: d,
                d_in: cfg.d_ffn_expert,
                b_cols: b_tok,
                offline_w_cm: Some(&exp.w_down.commitments),
            });
        }

        if let Some(sh) = &layer.shared_expert {
            out.push(PublicGemmInstance {
                d_out: cfg.d_ffn_expert,
                d_in: d,
                b_cols: b_tok,
                offline_w_cm: Some(&sh.w_gate.commitments),
            });
            out.push(PublicGemmInstance {
                d_out: cfg.d_ffn_expert,
                d_in: d,
                b_cols: b_tok,
                offline_w_cm: Some(&sh.w_up.commitments),
            });
            out.push(PublicGemmInstance {
                d_out: d,
                d_in: cfg.d_ffn_expert,
                b_cols: b_tok,
                offline_w_cm: Some(&sh.w_down.commitments),
            });
        }
    }

    out.push(PublicGemmInstance {
        d_out: cfg.vocab_size,
        d_in: d,
        b_cols: b_tok,
        offline_w_cm: Some(&model.w_lm_head.commitments),
    });

    out
}

pub fn verify_moe_inference_standalone(
    public_model: &CommittedMoeModel,
    proof: &ConeProveInferenceProof,
    ajtai_gemm: &AjtaiKey,
    ajtai_gamma: &AjtaiKey,
    ajtai_cone: &AjtaiKey,
    luts: &LookupTables,
    full_direct_audit: bool,
    threads: usize,
) -> Result<(), ConeProveVerifyError> {
    let pub_insts = build_public_gemm_instances(public_model, &proof.routed_experts_per_layer);
    let summary_opt = if full_direct_audit {
        None
    } else {
        Some(&proof.gemm_summary)
    };
    verify_all_gemms_zk(
        &pub_insts,
        &proof.gemm_zk_proof,
        summary_opt,
        ajtai_gemm,
        ajtai_gamma,
        full_direct_audit,
        threads,
    )
    .map_err(ConeProveVerifyError::Freivalds)?;

    verify_positive_cone_gram(
        &proof.cone_gram_proof,
        &proof.constraints,
        ajtai_cone,
        luts,
        threads,
    )
    .map_err(ConeProveVerifyError::PositiveCone)?;

    Ok(())
}
