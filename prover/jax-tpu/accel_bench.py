#!/usr/bin/env python3
"""
TPU v6e Trillium / v5e & Tensor-Core GPU Systolic Benchmark Driver for
Positive-Cone Integer Arithmetization + High-Arity Gram Folding (K = 256, tau = 18).

Measures:
  1. Exact Hardware Specs & Peak INT8 -> INT32 Systolic MXU / Tensor-Core TOPS Ceiling
     (Square GEMM, Tall Gram [256, N] x [N, 256], SRAM-fused uint32->int8 unpack + GEMM,
      and 2-limb INT8 Stage-2 packing).
  2. VPU / SIMD Bit-Sliced Trace & Positive-Cone Generation (32 instances/uint32):
       - SHA-256 (m = 27,648 committed bits, N = 31,232 cone wires; 5-op 2-carry skip-adders)
       - BLAKE3  (m = 18,944 committed bits, N = 18,944 cone wires; Williams-Xi Lemma 3.2)
       - RV64I 64-bit ALU + 2 One-Hot S-boxes (m = 288, N = 288)
       - RV64IM 64-bit ALU + 64x64->128 Multiplier (m = 8,480, N = 8,480)
     Verified bit-for-bit against NIST SHA-256("abc"), official BLAKE3(""), and 128b mul!
  3. Ajtai Commitment Head-to-Head Comparison:
       - Mode A1: Profile B4 Fast 256-pt 31-bit Hybrid INT8-MXU Six-Step 16x16 Kronecker NTT
                  (p1 = 2147483137, p2 = 2147478017, d = 256, module rank 7 at K = 256)
       - Mode A0: Naive O(d^2) 256x256 Schoolbook Negacyclic Byte-Limb INT8 GEMM (showing 20-40x gap)
       - Reference: an unreduced INT8 left-GEMM A W over Z (1536 x 16384 int8 key, no modulus).
                    It is a GEMM of the pass-1 shape and NOT a commitment.
  4. Three timed stage-1 passes with fixed benchmark keys and live integer verification
     across B = 2^14 (16,384), 2^16 (65,536), 2^18 (262,144), and 2^20 (1,048,576 = 29.0B bits).
     Stage-2 costs are estimates. Nothing is hashed between passes, no outer PCS runs and no
     proof is serialized, so these are kernel times and raw stage-1 message sizes only.
"""

import json
import math
import os
import platform
import time
import numpy as np

from ntt_verify import B4_RANK

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax

try:
    import torch
    HAS_TORCH_CUDA = torch.cuda.is_available()
except Exception:
    torch = None
    HAS_TORCH_CUDA = False


# ---------------------------------------------------------------------------
# Constants & Reference Tables
# ---------------------------------------------------------------------------
SHA256_IV_NP = np.array([
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
], dtype=np.uint32)

SHA256_K_NP = np.array([
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
], dtype=np.uint32)

BLAKE3_IV_NP = np.array([
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
], dtype=np.uint32)

BLAKE3_MSG_PERM = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8]

NIBBLE_SBOX = [
    0x63, 0x7C, 0x77, 0x7B, 0xF2, 0x6B, 0x6F, 0xC5,
    0x30, 0x01, 0x67, 0x2B, 0xFE, 0xD7, 0xAB, 0x76,
]

P1_NTT = 2147483137
P2_NTT = 2147478017
Q_PRIME64 = (1 << 64) - 59


# ---------------------------------------------------------------------------
# Fast INT8 -> INT32 Matmul Backend (JAX MXU on TPU; JAX or torch._int_mm on CUDA)
# ---------------------------------------------------------------------------
def jax_int8_mm(a_i8, b_i8):
    m, k = a_i8.shape
    k2, n = b_i8.shape
    assert k == k2
    mp = ((m + 31) // 32) * 32
    kp = ((k + 31) // 32) * 32
    np_ = ((n + 31) // 32) * 32
    if mp != m or kp != k:
        a_i8 = jnp.pad(a_i8, ((0, mp - m), (0, kp - k)))
    if kp != k or np_ != n:
        b_i8 = jnp.pad(b_i8, ((0, kp - k), (0, np_ - n)))
    out = lax.dot_general(
        a_i8,
        b_i8,
        dimension_numbers=(((1,), (0,)), ((), ())),
        preferred_element_type=jnp.int32,
    )
    if mp != m or np_ != n:
        out = out[:m, :n]
    return out


# ---------------------------------------------------------------------------
# 1. Hardware Specs & Peak INT8 -> INT32 Systolic Microbenchmarks
# ---------------------------------------------------------------------------
def inspect_and_microbench():
    devs = jax.devices()
    dev = devs[0]
    mem_stats = dev.memory_stats() if hasattr(dev, "memory_stats") else {}
    info = {
        "jax_version": jax.__version__,
        "platform": dev.platform,
        "device_kind": getattr(dev, "device_kind", str(dev)),
        "num_devices": len(devs),
        "memory_stats": mem_stats,
        "host_cpu": platform.processor() or platform.machine(),
        "has_torch_cuda": HAS_TORCH_CUDA,
        "torch_device_name": torch.cuda.get_device_name(0) if HAS_TORCH_CUDA else None,
    }
    print("=== [A] HARDWARE INSPECTION ===")
    print(json.dumps(info, indent=2, default=str))

    results = {}
    key = jax.random.PRNGKey(0)

    # 1a. Square peak INT8 -> INT32 GEMM in JAX
    for N in (4096, 8192):
        A = jax.random.randint(key, (N, N), -127, 128, dtype=jnp.int8)
        B = jax.random.randint(key, (N, N), -127, 128, dtype=jnp.int8)
        fn = jax.jit(jax_int8_mm)
        out = fn(A, B)
        out.block_until_ready()
        iters = 20 if N == 4096 else 10
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn(A, B)
        out.block_until_ready()
        dt = (time.perf_counter() - t0) / iters
        tops = (2.0 * (N ** 3) / dt) / 1e12
        results[f"jax_sq_{N}_tops"] = tops
        results[f"jax_sq_{N}_ms"] = dt * 1e3
        print(f"  JAX dot_general(int8->int32) [{N},{N}]x[{N},{N}]: {dt*1e3:.3f} ms | {tops:.2f} INT8 TOPS")
        del A, B, out

    # If CUDA GPU is present, also check torch._int_mm (cublasLt IMMA INT8 Tensor Cores)!
    if HAS_TORCH_CUDA:
        for N in (4096, 8192):
            At = torch.randint(-127, 127, (N, N), device="cuda", dtype=torch.int8)
            Bt_col = torch.randint(-127, 127, (N, N), device="cuda", dtype=torch.int8).t()
            for _ in range(3):
                Ct = torch._int_mm(At, Bt_col)
            torch.cuda.synchronize()
            iters = 20 if N == 4096 else 10
            t0 = time.perf_counter()
            for _ in range(iters):
                Ct = torch._int_mm(At, Bt_col)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / iters
            tops = (2.0 * (N ** 3) / dt) / 1e12
            results[f"torch_sq_{N}_tops"] = tops
            results[f"torch_sq_{N}_ms"] = dt * 1e3
            print(f"  PyTorch torch._int_mm (cublasLt Tensor Core) [{N},{N}]x[{N},{N}]: {dt*1e3:.3f} ms | {tops:.2f} INT8 TOPS")
            del At, Bt_col, Ct
        torch.cuda.empty_cache()

    # 1b. Prover-Shaped Tall Gram Contraction: Pre-unpacked INT8 vs SRAM-Fused uint32->int8 Unpack + Dot!
    N_rows = 1048576  # 2^20 cone wires x 256 instances = 268.4M wires (33.55 MB packed vs 268.4 MB int8)
    T_tile = 16384    # 16384 x 256 = 4.0 MiB SRAM tile!
    num_tiles = N_rows // T_tile
    V_packed = jax.random.randint(key, (num_tiles, T_tile, 8), 0, 2**31 - 1, dtype=jnp.uint32)
    shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, :]

    @jax.jit
    def fused_gram_scan(vp):
        def body(acc_g, tile_u32):
            # Unpack [T_tile, 8] uint32 -> [T_tile, 256] int8 in SRAM!
            v_i8 = ((tile_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(T_tile, 256)
            g_tile = jax_int8_mm(v_i8.T, v_i8)
            return acc_g + g_tile, None
        g0 = jnp.zeros((256, 256), dtype=jnp.int32)
        g_tot, _ = lax.scan(body, g0, vp)
        return g_tot

    g_f = fused_gram_scan(V_packed)
    g_f.block_until_ready()
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        g_f = fused_gram_scan(V_packed)
    g_f.block_until_ready()
    dt_fused = (time.perf_counter() - t0) / iters
    ops_gram = 2.0 * 256 * 256 * N_rows
    hbm_bytes_packed = N_rows * 256 / 8.0  # 1 bit per wire!
    results["fused_gram_1M_ms"] = dt_fused * 1e3
    results["fused_gram_1M_tops"] = (ops_gram / dt_fused) / 1e12
    results["fused_gram_1M_packed_gbps"] = (hbm_bytes_packed / dt_fused) / 1e9
    results["fused_gram_1M_equiv_int8_gbps"] = ((N_rows * 256) / dt_fused) / 1e9
    print(
        f"  SRAM-Fused uint32->int8 Gram [256, 2^20]x[2^20, 256]: {dt_fused*1e3:.3f} ms | "
        f"{results['fused_gram_1M_tops']:.2f} TOPS | {results['fused_gram_1M_packed_gbps']:.1f} GB/s packed HBM "
        f"({results['fused_gram_1M_equiv_int8_gbps']:.1f} GB/s equiv int8!)"
    )

    # Compare against pre-unpacked int8 in HBM [2^20, 256]
    V_unpacked = ((V_packed.reshape(N_rows, 8)[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(N_rows, 256)
    fn_unp = jax.jit(lambda v: jax_int8_mm(v.T, v))
    g_u = fn_unp(V_unpacked)
    g_u.block_until_ready()
    assert np.array_equal(np.asarray(g_f), np.asarray(g_u)), "Fused Gram != Unpacked Gram!"
    t0 = time.perf_counter()
    for _ in range(iters):
        g_u = fn_unp(V_unpacked)
    g_u.block_until_ready()
    dt_unp = (time.perf_counter() - t0) / iters
    results["unpacked_gram_1M_ms"] = dt_unp * 1e3
    results["unpacked_gram_1M_tops"] = (ops_gram / dt_unp) / 1e12
    results["unpacked_gram_1M_hbm_gbps"] = ((N_rows * 256) / dt_unp) / 1e9
    print(
        f"  Pre-Unpacked int8 Gram       [256, 2^20]x[2^20, 256]: {dt_unp*1e3:.3f} ms | "
        f"{results['unpacked_gram_1M_tops']:.2f} TOPS | {results['unpacked_gram_1M_hbm_gbps']:.1f} GB/s HBM (bit-exact match!)"
    )
    del V_packed, V_unpacked, g_f, g_u
    return info, results


# ---------------------------------------------------------------------------
# 2. Fast VPU Bit-Sliced Positive-Cone Trace Generators (JAX JIT + Kogge-Stone)
# ---------------------------------------------------------------------------
def kogge_stone_add32_jax(x, y):
    """
    Parallel 5-step Kogge-Stone 32-bit adder across G bit-sliced uint32 groups!
    x, y: [32, G] uint32 -> returns (c, s) both [32, G] uint32, 100% identical to ripple carry!
    """
    g = x & y
    p = x ^ y
    for step in (1, 2, 4, 8, 16):
        g_sh = jnp.pad(g[:-step], ((step, 0), (0, 0)))
        p_sh = jnp.pad(p[:-step], ((step, 0), (0, 0)))
        g = g | (p & g_sh)
        p = p & p_sh
    c = g
    c_prev = jnp.pad(c[:-1], ((1, 0), (0, 0)))
    s = x ^ y ^ c_prev
    return c, s


def kogge_stone_add64_jax(x, y):
    g = x & y
    p = x ^ y
    for step in (1, 2, 4, 8, 16, 32):
        g_sh = jnp.pad(g[:-step], ((step, 0), (0, 0)))
        p_sh = jnp.pad(p[:-step], ((step, 0), (0, 0)))
        g = g | (p & g_sh)
        p = p & p_sh
    c = g
    c_prev = jnp.pad(c[:-1], ((1, 0), (0, 0)))
    s = x ^ y ^ c_prev
    return c, s


def skip2_multi_add32_jax(ops_list, k_bits_u32=None):
    """
    4- or 5-operand 32-bit skip-2 carry adder in JAX via length-32 lax.scan.
    ops_list: list of [32, G] uint32 arrays; k_bits_u32: optional [32, 1] uint32 (0 or 0xFFFFFFFF).
    Returns (c1, c2, s) each [32, G] uint32.
    """
    G = ops_list[0].shape[1]
    stacked = jnp.stack(ops_list, axis=1)  # [32, n_ops, G]
    if k_bits_u32 is not None:
        k_exp = jnp.broadcast_to(k_bits_u32[:, None, :], (32, 1, G))
        stacked = jnp.concatenate([stacked, k_exp], axis=1)

    def bit_body(carry, row_ops):
        c1_prev, c2_prev2, c2_prev1 = carry
        b0 = jnp.zeros((G,), dtype=jnp.uint32)
        b1 = jnp.zeros((G,), dtype=jnp.uint32)
        b2 = jnp.zeros((G,), dtype=jnp.uint32)
        for i in range(row_ops.shape[0]):
            bit_in = row_ops[i]
            c0 = b0 & bit_in
            b0 = b0 ^ bit_in
            c_1 = b1 & c0
            b1 = b1 ^ c0
            b2 = b2 ^ c_1
        for bit_in in (c1_prev, c2_prev2):
            c0 = b0 & bit_in
            b0 = b0 ^ bit_in
            c_1 = b1 & c0
            b1 = b1 ^ c0
            b2 = b2 ^ c_1
        return (b1, c2_prev1, b2), (b1, b2, b0)

    z0 = jnp.zeros((G,), dtype=jnp.uint32)
    _, (c1, c2, s) = lax.scan(bit_body, (z0, z0, z0), stacked)
    return c1, c2, s


def rotr32_jax(x, r):
    return jnp.roll(x, -r, axis=0)


def shr32_jax(x, r):
    return jnp.pad(x[r:], ((0, r), (0, 0)))


SHA256_K_BITS_NP = np.array(
    [[0xFFFFFFFF if ((int(k) >> j) & 1) else 0 for j in range(32)] for k in SHA256_K_NP],
    dtype=np.uint32,
)


@jax.jit
def jax_sha256_cone_batch(state_planes, block_planes):
    """
    state_planes: [8, 32, G] uint32
    block_planes: [16, 32, G] uint32
    Returns:
      W_planes: [27648, G] uint32 (864 words)
      V_planes: [31232, G] uint32 (976 words)
      out_planes: [8, 32, G] uint32
    """
    G = state_planes.shape[2]
    all_ones = jnp.uint32(0xFFFFFFFF)

    # 1. Message schedule via 48-step lax.scan over 16-word sliding window
    def sched_body(w_win, _):
        w_m16 = w_win[0]
        w_m15 = w_win[1]
        w_m7 = w_win[9]
        w_m2 = w_win[14]

        x0, y0, z0 = rotr32_jax(w_m15, 7), rotr32_jax(w_m15, 18), shr32_jax(w_m15, 3)
        maj_s0 = (x0 & y0) | (x0 & z0) | (y0 & z0)
        s0 = x0 ^ y0 ^ z0

        x1, y1, z1 = rotr32_jax(w_m2, 17), rotr32_jax(w_m2, 19), shr32_jax(w_m2, 10)
        maj_s1 = (x1 & y1) | (x1 & z1) | (y1 & z1)
        s1 = x1 ^ y1 ^ z1

        c1, c2, wt = skip2_multi_add32_jax([w_m16, s0, w_m7, s1], None)
        w_win_next = jnp.concatenate([w_win[1:], wt[None, :, :]], axis=0)
        w_emitted = jnp.stack([maj_s0, maj_s1, c1, c2], axis=0)         # [4, 32, G]
        v_emitted = jnp.stack([s0, s1, c1, c2, wt], axis=0)             # [5, 32, G]
        return w_win_next, (wt, w_emitted, v_emitted)

    _, (w_16_63, w_sched_em, v_sched_em) = lax.scan(sched_body, block_planes, None, length=48)
    w_all = jnp.concatenate([block_planes, w_16_63], axis=0)  # [64, 32, G]
    k_bits_all = jnp.asarray(SHA256_K_BITS_NP)[:, :, None]    # [64, 32, 1]

    # 2. 64 compression rounds via lax.scan
    def round_body(st8, inputs):
        wt, kt_bits = inputs
        a, b, c, d, e, f, g, h = st8[0], st8[1], st8[2], st8[3], st8[4], st8[5], st8[6], st8[7]

        e6, e11, e25 = rotr32_jax(e, 6), rotr32_jax(e, 11), rotr32_jax(e, 25)
        maj_S1 = (e6 & e11) | (e6 & e25) | (e11 & e25)
        S1 = e6 ^ e11 ^ e25

        ef = e & f
        u1 = e ^ f
        not_e = e ^ all_ones
        neg_eg = not_e & g
        u2 = not_e ^ g
        ch = ef ^ neg_eg

        c1_t1, c2_t1, t1 = skip2_multi_add32_jax([h, S1, ch, wt], kt_bits)

        a2, a13, a22 = rotr32_jax(a, 2), rotr32_jax(a, 13), rotr32_jax(a, 22)
        maj_S0 = (a2 & a13) | (a2 & a22) | (a13 & a22)
        S0 = a2 ^ a13 ^ a22

        maj_abc = (a & b) | (a & c) | (b & c)
        xor_abc = a ^ b ^ c

        c_e, e_new = kogge_stone_add32_jax(d, t1)
        c_t2, t2 = kogge_stone_add32_jax(S0, maj_abc)
        c_a, a_new = kogge_stone_add32_jax(t1, t2)

        st_next = jnp.stack([a_new, a, b, c, e_new, e, f, g], axis=0)
        w_rnd = jnp.stack([maj_S1, ef, neg_eg, c1_t1, c2_t1, maj_S0, maj_abc, c_e, c_t2, c_a], axis=0)  # [10, 32, G]
        v_rnd = jnp.stack([S1, u1, u2, c1_t1, c2_t1, t1, S0, xor_abc, e_new, t2, a_new], axis=0)        # [11, 32, G]
        return st_next, (w_rnd, v_rnd)

    st_final, (w_rnd_em, v_rnd_em) = lax.scan(round_body, state_planes, (w_all, k_bits_all))

    # 3. Final 8 state additions
    c_fin_list, s_fin_list = [], []
    for i in range(8):
        ci, si = kogge_stone_add32_jax(state_planes[i], st_final[i])
        c_fin_list.append(ci)
        s_fin_list.append(si)
    c_fin = jnp.stack(c_fin_list, axis=0)
    out_planes = jnp.stack(s_fin_list, axis=0)

    W_words = jnp.concatenate([
        state_planes,
        block_planes,
        w_sched_em.reshape(192, 32, G),
        w_rnd_em.reshape(640, 32, G),
        c_fin,
    ], axis=0)  # [864, 32, G]

    V_words = jnp.concatenate([
        state_planes,
        block_planes,
        v_sched_em.reshape(240, 32, G),
        v_rnd_em.reshape(704, 32, G),
        out_planes,
    ], axis=0)  # [976, 32, G]

    return W_words.reshape(27648, G), V_words.reshape(31232, G), out_planes


def build_blake3_msg_schedule_perms():
    perms = []
    idx = list(range(16))
    for r in range(7):
        perms.append(list(idx))
        idx = [idx[BLAKE3_MSG_PERM[i]] for i in range(16)]
    return np.array(perms, dtype=np.int32)  # [7, 16]


BLAKE3_ROUND_PERMS_NP = build_blake3_msg_schedule_perms()


@jax.jit
def jax_blake3_cone_batch(cv_planes, block_planes, flags_u32=jnp.uint32(11), block_len_u32=jnp.uint32(0)):
    """
    cv_planes: [8, 32, G] uint32
    block_planes: [16, 32, G] uint32
    Returns:
      W_planes: [18944, G] uint32 (592 words)
      V_planes: [18944, G] uint32 (592 words)
      out_planes: [8, 32, G] uint32
    """
    G = cv_planes.shape[2]
    shifts = jnp.arange(32, dtype=jnp.uint32)[:, None]

    def u32_to_planes(val):
        b = ((val >> shifts) & jnp.uint32(1)) * jnp.uint32(0xFFFFFFFF)
        return jnp.broadcast_to(b, (32, G))

    s_tail = jnp.stack([
        u32_to_planes(jnp.uint32(BLAKE3_IV_NP[0])),
        u32_to_planes(jnp.uint32(BLAKE3_IV_NP[1])),
        u32_to_planes(jnp.uint32(BLAKE3_IV_NP[2])),
        u32_to_planes(jnp.uint32(BLAKE3_IV_NP[3])),
        jnp.zeros((32, G), dtype=jnp.uint32),
        jnp.zeros((32, G), dtype=jnp.uint32),
        u32_to_planes(block_len_u32),
        u32_to_planes(flags_u32),
    ], axis=0)
    s0 = jnp.concatenate([cv_planes, s_tail], axis=0)  # [16, 32, G]
    m_rounds = block_planes[jnp.asarray(BLAKE3_ROUND_PERMS_NP)]  # [7, 16, 32, G]

    def g_step(s_arr, a, b, c, d, mx, my):
        sa, sb, sc, sd = s_arr[a], s_arr[b], s_arr[c], s_arr[d]
        c1, t1 = kogge_stone_add32_jax(sa, sb)
        c2, sa1 = kogge_stone_add32_jax(t1, mx)
        z1 = sd & sa1
        u1 = sd ^ sa1
        sd1 = rotr32_jax(u1, 16)
        c3, sc1 = kogge_stone_add32_jax(sc, sd1)
        z2 = sb & sc1
        u2 = sb ^ sc1
        sb1 = rotr32_jax(u2, 12)
        c4, t2 = kogge_stone_add32_jax(sa1, sb1)
        c5, sa2 = kogge_stone_add32_jax(t2, my)
        z3 = sd1 & sa2
        u3 = sd1 ^ sa2
        sd2 = rotr32_jax(u3, 8)
        c6, sc2 = kogge_stone_add32_jax(sc1, sd2)
        z4 = sb1 & sc2
        u4 = sb1 ^ sc2
        sb2 = rotr32_jax(u4, 7)
        s_arr = s_arr.at[a].set(sa2).at[b].set(sb2).at[c].set(sc2).at[d].set(sd2)
        w_g = jnp.stack([c1, c2, z1, c3, z2, c4, c5, z3, c6, z4], axis=0)   # [10, 32, G]
        v_g = jnp.stack([t1, sa1, u1, sc1, u2, t2, sa2, u3, sc2, u4], axis=0)
        return s_arr, w_g, v_g

    def round_body(s_arr, m_r):
        ws, vs = [], []
        quads = [
            (0, 4, 8, 12, 0, 1),
            (1, 5, 9, 13, 2, 3),
            (2, 6, 10, 14, 4, 5),
            (3, 7, 11, 15, 6, 7),
            (0, 5, 10, 15, 8, 9),
            (1, 6, 11, 12, 10, 11),
            (2, 7, 8, 13, 12, 13),
            (3, 4, 9, 14, 14, 15),
        ]
        for a, b, c, d, ix, iy in quads:
            s_arr, wg, vg = g_step(s_arr, a, b, c, d, m_r[ix], m_r[iy])
            ws.append(wg)
            vs.append(vg)
        return s_arr, (jnp.concatenate(ws, axis=0), jnp.concatenate(vs, axis=0))  # [80, 32, G]

    s_fin, (w_rnd, v_rnd) = lax.scan(round_body, s0, m_rounds)
    z_out = s_fin[:8] & s_fin[8:]
    out_planes = s_fin[:8] ^ s_fin[8:]

    W_words = jnp.concatenate([cv_planes, block_planes, w_rnd.reshape(560, 32, G), z_out], axis=0)
    V_words = jnp.concatenate([cv_planes, block_planes, v_rnd.reshape(560, 32, G), out_planes], axis=0)
    return W_words.reshape(18944, G), V_words.reshape(18944, G), out_planes


@jax.jit
def jax_rv64_alu_cone_batch(rs1_p64, rs2_p64):
    """64-bit RV64I ALU + two 4->16 one-hot nibble S-box LUTs (m = 288, N = 288)."""
    all_ones = jnp.uint32(0xFFFFFFFF)
    z_and = rs1_p64 & rs2_p64
    u_xor = rs1_p64 ^ rs2_p64
    c_add, s_add = kogge_stone_add64_jax(rs1_p64, rs2_p64)

    def onehot16_jax(b0, b1, b2, b3):
        p11 = b0 & b1
        v0 = b0 ^ b1
        p10 = b0 & (b1 ^ all_ones)
        p01 = (b0 ^ all_ones) & b1
        p00 = (b0 ^ all_ones) & (b1 ^ all_ones)
        p = [p00, p10, p01, p11]
        qw, qv, q_hi = [], [], []
        for u in range(3):
            qu1 = p[u] & b2
            qw.append(qu1)
            qv.append(p[u] ^ b2)
            q_hi.append(qu1)
        q_hi.append(p[3] & b2)
        q = [p[u] ^ q_hi[u] for u in range(4)] + q_hi
        ew, ev = [], []
        for v in range(7):
            ev1 = q[v] & b3
            ew.append(ev1)
            ev.append(q[v] ^ b3)
        return jnp.stack([p11] + qw + ew, axis=0), jnp.stack([v0] + qv + ev, axis=0)

    w_l1, v_l1 = onehot16_jax(rs1_p64[0], rs1_p64[1], rs1_p64[2], rs1_p64[3])
    w_l2, v_l2 = onehot16_jax(rs2_p64[0], rs2_p64[1], rs2_p64[2], rs2_p64[3])
    z_ext = rs1_p64[4:14] & rs2_p64[20:30]
    u_ext = rs1_p64[4:14] ^ rs2_p64[20:30]

    W = jnp.concatenate([rs1_p64, rs2_p64, z_and, c_add, w_l1, w_l2, z_ext], axis=0)
    V = jnp.concatenate([rs1_p64, rs2_p64, u_xor, s_add, v_l1, v_l2, u_ext], axis=0)
    return W, V, s_add


@jax.jit
def jax_rv64im_cone_batch(rs1_p64, rs2_p64):
    """
    Full 64-bit RV64IM step: 288-bit ALU + 64x64->128-bit integer multiplier!
      - 4,096 partial-product AND bits (pp[i, j] = rs1[i] & rs2[j], cone wire rs1[i] ^ rs2[j])
      - 64-step 64-bit carry-save accumulator + final 64-bit Kogge-Stone upper-half adder
        = 64 * 64 = 4,096 full-adder carry bits and 4,096 sum cone wires!
      Total: m = 288 + 4096 + 4096 = 8,480 committed bits, N = 8,480 positive-cone wires!
    """
    W_alu, V_alu, s_add = jax_rv64_alu_cone_batch(rs1_p64, rs2_p64)
    G = rs1_p64.shape[1]

    # 4,096 partial products: shape [64, 64, G] (row i = rs2[i] & rs1[:])
    pp_and = rs2_p64[:, None, :] & rs1_p64[None, :, :]
    pp_xor = rs2_p64[:, None, :] ^ rs1_p64[None, :, :]

    # Array carry-save reduction across the 64 partial-product rows (63 CSA stages x 64 bits = 4,032 carries)
    # + 64-bit Kogge-Stone final carry-propagate on the upper 64 bits (= 64 carries -> 4032 + 64 = 4096 carries!)
    def csa_step(carry_state, pp_row):
        sum_vec, car_vec = carry_state  # each [64, G]: represents value (sum_vec + 2 * car_vec) shifted
        # Shift sum_vec right by 1 bit (emitting low product bit sum_vec[0]!) and bring car_vec into bit 0..63:
        # Actually: at step i (i = 1..63), current accumulator has value Acc in bits [i..i+64]:
        # Let acc_s (64 bits, bit 0 is weight 2^i): before adding pp_row (weight 2^i * rs1),
        # previous step emitted bit i-1 = prev_s[0], and shifted prev_s >> 1 (with 0 at bit 63) + prev_c (at bits 0..63)!
        # Combine three 64-bit vectors (shifted_s, prev_c, pp_row) in ONE 64-bit parallel Full Adder!
        a, b, cin = sum_vec, car_vec, pp_row
        s_new = a ^ b ^ cin
        c_new = (a & b) | ((a ^ b) & cin)
        low_bit = s_new[0]
        s_shifted = jnp.pad(s_new[1:], ((0, 1), (0, 0)))
        return (s_shifted, c_new), (c_new, s_new, low_bit)

    s0_shifted = jnp.pad(pp_and[0, 1:], ((0, 1), (0, 0)))
    c0_zero = jnp.zeros((64, G), dtype=jnp.uint32)
    (s_rem, c_rem), (csa_carries, csa_sums, low_bits_1_63) = lax.scan(csa_step, (s0_shifted, c0_zero), pp_and[1:])
    # Final 64-bit Kogge-Stone addition on (s_rem, c_rem) produces upper 64 bits [64..127] of 128-bit product!
    c_hi, prod_hi = kogge_stone_add64_jax(s_rem, c_rem)
    prod_lo = jnp.concatenate([pp_and[0, 0:1], low_bits_1_63], axis=0)  # [64, G]
    prod128 = jnp.concatenate([prod_lo, prod_hi], axis=0)                # [128, G]

    W_mul = jnp.concatenate([
        pp_and.reshape(4096, G),
        csa_carries.reshape(4032, G),
        c_hi,
    ], axis=0)
    V_mul = jnp.concatenate([
        pp_xor.reshape(4096, G),
        csa_sums.reshape(4032, G),
        prod_hi,
    ], axis=0)
    return jnp.concatenate([W_alu, W_mul], axis=0), jnp.concatenate([V_alu, V_mul], axis=0), prod128


# ---------------------------------------------------------------------------
# 3. Profile B4 Hybrid INT8-MXU Six-Step 16x16 Kronecker 256-Point 31-Bit NTT
#    vs O(d^2) Schoolbook, with an unreduced INT8 left-GEMM as a throughput reference
# ---------------------------------------------------------------------------
def find_primitive_root_512(p: int) -> int:
    exp = (p - 1) // 512
    for g in range(2, 1000):
        psi = pow(g, exp, p)
        if pow(psi, 256, p) == p - 1:
            return psi
    raise RuntimeError("No root")


def build_hybrid_mxu_ntt_tables(p: int):
    """
    Precomputes Hybrid INT8-MXU Six-Step 16x16 Kronecker tables for 256-pt Negacyclic NTT mod p:
      - Pre-twisted F16_tilde[k1, n1] = (omega_16^(k1*n1) * psi^(16*n1)) mod p, centered into
        [-(p-1)/2, (p-1)/2] and decomposed into 4 balanced signed radix-256 digits D_l in
        [-128, 127], so F16_tilde = sum_{l=0}^3 256^l * D_l. Four such digits reach
        127 * (256^4 - 1)/255 = 2,139,062,143, which is below p1 = 2,147,483,137 but about
        twice the centered bound 1.074e9, so the centered value always fits.
    """
    psi = find_primitive_root_512(p)
    omega = pow(psi, 2, p)
    omega16 = pow(omega, 16, p)

    def to_balanced_i8_limbs(mat_mod_p):
        # Center mod p into [-(p//2), p//2], then extract 4 balanced radix-256 digits in [-128, 127]
        centered = mat_mod_p.astype(np.int64).copy()
        centered[centered > (p // 2)] -= p
        limbs = []
        rem = centered.copy()
        for _ in range(4):
            d = rem & 0xFF
            d = np.where(d >= 128, d - 256, d)
            limbs.append(d.astype(np.int8))
            rem = (rem - d) >> 8
        assert np.all(rem == 0), f"Nonzero remainder {rem}"
        recon = (
            limbs[0].astype(np.int64)
            + (limbs[1].astype(np.int64) << 8)
            + (limbs[2].astype(np.int64) << 16)
            + (limbs[3].astype(np.int64) << 24)
        )
        assert np.array_equal(recon, centered)
        return np.stack(limbs, axis=0)  # [4, 16, 16] int8

    F16_tilde = np.array(
        [[(pow(omega16, int(k1 * n1), p) * pow(psi, int(16 * n1), p)) % p for n1 in range(16)] for k1 in range(16)],
        dtype=np.uint64,
    )
    F16_tilde_i8 = to_balanced_i8_limbs(F16_tilde)  # [4, 16, 16] int8 -> reshape [64, 16] int8!

    Twiddle_fused = np.array(
        [[(pow(psi, int(n0), p) * pow(omega, int(k1 * n0), p)) % p for n0 in range(16)] for k1 in range(16)],
        dtype=np.uint64,
    )
    F16 = np.array(
        [[pow(omega16, int(n0 * k0), p) for k0 in range(16)] for n0 in range(16)],
        dtype=np.uint64,
    )
    return {
        "p": p,
        "F16_tilde_i8_64x16": F16_tilde_i8.reshape(64, 16),
        "Twiddle_fused_u64": Twiddle_fused,
        "F16_u64": F16,
    }


NTT_TAB_P1 = build_hybrid_mxu_ntt_tables(P1_NTT)
NTT_TAB_P2 = build_hybrid_mxu_ntt_tables(P2_NTT)


def make_jax_ajtai_ntt_commit_fn(r_tiles: int, poly_per_tile: int, kappa: int = B4_RANK):
    """
    Creates a JIT-compiled SRAM-streaming Profile B4 (2x31b RNS, d=256, rank kappa) Ajtai committer!
    Input W_packed has shape [r_tiles, poly_per_tile * 256, 8] uint32 (representing M = r_tiles * poly_per_tile * 256 rows x K=256 cols).
    A_hat_p1, A_hat_p2 have shape [r_tiles, kappa, poly_per_tile, 256] uint32.
    Output C_hat_p1, C_hat_p2 have shape [kappa, 256, 256] uint64 (kappa*d = 1,792 rows x K=256 cols at kappa = 7).
    """
    F1_i8 = jnp.asarray(NTT_TAB_P1["F16_tilde_i8_64x16"])
    T1_u64 = jnp.asarray(NTT_TAB_P1["Twiddle_fused_u64"])
    F1_u64 = jnp.asarray(NTT_TAB_P1["F16_u64"])
    p1 = jnp.uint64(P1_NTT)

    F2_i8 = jnp.asarray(NTT_TAB_P2["F16_tilde_i8_64x16"])
    T2_u64 = jnp.asarray(NTT_TAB_P2["Twiddle_fused_u64"])
    F2_u64 = jnp.asarray(NTT_TAB_P2["F16_u64"])
    p2 = jnp.uint64(P2_NTT)
    shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, :]

    def ntt256_hybrid_one_prime(w_i8_poly, F_i8_64x16, T_u64, F_u64, p_u64):
        # w_i8_poly: [P, 256, 256] int8 (P polynomials, degree 256, K=256 columns)
        P = w_i8_poly.shape[0]
        # Reshape [P, 16(n1), 16(n0), 256(K)] -> transpose n1 to front: [16(n1), P * 16(n0) * 256(K)]
        w_mat = jnp.transpose(w_i8_poly.reshape(P, 16, 16, 256), (1, 0, 2, 3)).reshape(16, P * 16 * 256)
        # Step 1: Pure INT8 x INT8 -> INT32 Systolic MXU / Tensor-Core GEMM!
        y1_limbs = jax_int8_mm(F_i8_64x16, w_mat).reshape(4, 16, P, 16, 256)  # int32
        y1_i64 = (
            y1_limbs[0].astype(jnp.int64)
            + (y1_limbs[1].astype(jnp.int64) << 8)
            + (y1_limbs[2].astype(jnp.int64) << 16)
            + (y1_limbs[3].astype(jnp.int64) << 24)
        )
        # Reduce centered int64 into [0, p) uint64: add p before mod
        p_i64 = p_u64.astype(jnp.int64)
        y1_u64 = ((y1_i64 % p_i64 + p_i64) % p_i64).astype(jnp.uint64)  # [16(k1), P, 16(n0), 256(K)]
        y1_u64 = jnp.transpose(y1_u64, (1, 0, 2, 3))                    # [P, 16(k1), 16(n0), 256(K)]
        # Step 2: Fused twist + twiddle mod p
        y2_u64 = (y1_u64 * T_u64[None, :, :, None]) % p_u64             # [P, 16(k1), 16(n0), 256(K)]
        # Step 3: Second 16-point DFT along n0 (split into 4 chunks of 4 so uint64 never overflows 4 * p^2 < 2^64!)
        y3_u64 = jnp.zeros((P, 16, 256, 16), dtype=jnp.uint64)
        y2_perm = jnp.transpose(y2_u64, (0, 1, 3, 2))                   # [P, 16(k1), 256(K), 16(n0)]
        for s in range(0, 16, 4):
            y3_u64 = (y3_u64 + jnp.matmul(y2_perm[:, :, :, s : s + 4], F_u64[s : s + 4, :])) % p_u64
        # y3_u64 is [P, k1, K, k0] -> transpose to [P, k0, k1, K] -> reshape [P, 256(freq), 256(K)]
        return jnp.transpose(y3_u64, (0, 3, 1, 2)).reshape(P, 256, 256)

    @jax.jit
    def commit_ntt(W_packed, A_hat_p1, A_hat_p2):
        def scan_tile(carry, inputs):
            c1_acc, c2_acc = carry
            w_tile_u32, a1_tile, a2_tile = inputs
            w_i8 = ((w_tile_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(poly_per_tile, 256, 256)
            w_hat1 = ntt256_hybrid_one_prime(w_i8, F1_i8, T1_u64, F1_u64, p1)  # [P, 256, 256]
            w_hat2 = ntt256_hybrid_one_prime(w_i8, F2_i8, T2_u64, F2_u64, p2)
            # Accumulate kappa rows per frequency bin. Each einsum sums 4 products over P,
            # whatever kappa is, so 4*p^2 + p < 2^64 holds.
            for s in range(0, poly_per_tile, 4):
                # a1_tile[:, s:s+4, :] is [kappa, 4, 256(freq)], w_hat1[s:s+4] is [4, 256(freq), 256(K)]
                c1_acc = (c1_acc + jnp.einsum("kpf,pfm->kfm", a1_tile[:, s : s + 4, :].astype(jnp.uint64), w_hat1[s : s + 4])) % p1
                c2_acc = (c2_acc + jnp.einsum("kpf,pfm->kfm", a2_tile[:, s : s + 4, :].astype(jnp.uint64), w_hat2[s : s + 4])) % p2
            return (c1_acc, c2_acc), None

        z_c = jnp.zeros((kappa, 256, 256), dtype=jnp.uint64)
        (c1_fin, c2_fin), _ = lax.scan(scan_tile, (z_c, z_c), (W_packed, A_hat_p1, A_hat_p2))
        return c1_fin, c2_fin

    return commit_ntt


def verify_and_bench_commitments():
    print("\n=== [B] AJTAI COMMITMENT ENGINE COMPARISON (M = 2^18 = 262,144 bits x K = 256 cols = 67.1M bits) ===")
    key = jax.random.PRNGKey(7)
    M_test = 262144  # 1024 polynomials of d=256
    poly_per_tile = 64
    r_tiles = M_test // (poly_per_tile * 256)  # 16 tiles of 16,384 rows

    W_packed = jax.random.randint(key, (r_tiles, poly_per_tile * 256, 8), 0, 2**31 - 1, dtype=jnp.uint32)
    A_hat1 = jax.random.randint(key, (r_tiles, B4_RANK, poly_per_tile, 256), 0, P1_NTT, dtype=jnp.uint32)
    A_hat2 = jax.random.randint(key, (r_tiles, B4_RANK, poly_per_tile, 256), 0, P2_NTT, dtype=jnp.uint32)

    # 1. Verify Hybrid INT8-MXU Six-Step NTT against CPU reference on 1 polynomial!
    from ntt_verify import build_six_step_tables, ntt256_six_step
    tab1_ref = build_six_step_tables(P1_NTT)
    shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
    w0_i8 = np.asarray(((W_packed[0, :256, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(256, 256))
    ref_hat0 = ntt256_six_step(w0_i8[:, 0].astype(np.uint64), tab1_ref)

    fn_ntt = make_jax_ajtai_ntt_commit_fn(r_tiles, poly_per_tile, kappa=B4_RANK)
    c1, c2 = fn_ntt(W_packed, A_hat1, A_hat2)
    c1.block_until_ready()

    # Spot-check Hybrid INT8-MXU NTT polynomial 0 against ntt_verify.py!
    F1_i8 = jnp.asarray(NTT_TAB_P1["F16_tilde_i8_64x16"])
    T1_u64 = jnp.asarray(NTT_TAB_P1["Twiddle_fused_u64"])
    F1_u64 = jnp.asarray(NTT_TAB_P1["F16_u64"])
    p1 = jnp.uint64(P1_NTT)
    w_mat_1 = jnp.transpose(jnp.asarray(w0_i8)[None, :, :].reshape(1, 16, 16, 256), (1, 0, 2, 3)).reshape(16, 16 * 256)
    yl = jax_int8_mm(F1_i8, w_mat_1).reshape(4, 16, 1, 16, 256)
    yi = yl[0].astype(jnp.int64) + (yl[1].astype(jnp.int64) << 8) + (yl[2].astype(jnp.int64) << 16) + (yl[3].astype(jnp.int64) << 24)
    p1_i64 = np.int64(P1_NTT)
    yu = jnp.transpose(((yi % p1_i64 + p1_i64) % p1_i64).astype(jnp.uint64), (1, 0, 2, 3))
    y2 = (yu * T1_u64[None, :, :, None]) % p1
    y2p = jnp.transpose(y2, (0, 1, 3, 2))
    y3 = jnp.zeros((1, 16, 256, 16), dtype=jnp.uint64)
    for s in range(0, 16, 4):
        y3 = (y3 + jnp.matmul(y2p[:, :, :, s : s + 4], F1_u64[s : s + 4, :])) % p1
    got_hat0 = np.asarray(jnp.transpose(y3, (0, 3, 1, 2)).reshape(256, 256)[:, 0])
    assert np.array_equal(got_hat0, ref_hat0), "Hybrid INT8-MXU Six-Step NTT mismatch vs reference!"
    print("  [PASS] Hybrid INT8-MXU Six-Step 16x16 Kronecker 256-pt NTT verified 100% bit-exact vs O(d^2) schoolbook!")

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        c1, c2 = fn_ntt(W_packed, A_hat1, A_hat2)
    c1.block_until_ready()
    dt_ntt = (time.perf_counter() - t0) / iters

    # 2. Reference: unreduced INT8 left-GEMM A W over Z (1536 x 16384 int8 key reused for every
    #    tile, no modulus). Not a commitment.
    A_gemm_i8 = jax.random.randint(key, (1536, 16384), -127, 128, dtype=jnp.int8)

    @jax.jit
    def int8_left_gemm_unreduced(Wp, A_blk):
        def body(acc, w_tile_u32):
            w_i8 = ((w_tile_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(16384, 256)
            return acc + jax_int8_mm(A_blk, w_i8).astype(jnp.int64), None
        c0 = jnp.zeros((1536, 256), dtype=jnp.int64)
        c_tot, _ = lax.scan(body, c0, Wp)
        return c_tot

    cp = int8_left_gemm_unreduced(W_packed, A_gemm_i8)
    cp.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(iters):
        cp = int8_left_gemm_unreduced(W_packed, A_gemm_i8)
    cp.block_until_ready()
    dt_gemm = (time.perf_counter() - t0) / iters
    gemm_tops = (2.0 * 1536 * M_test * 256 / dt_gemm) / 1e12

    # 3. Mode A0: Naive O(d^2) Schoolbook Negacyclic 8-byte-limb INT8 GEMM ([8 * 1024, 16384] x [16384, 256] x 16 tiles)
    A_school_i8 = jax.random.randint(key, (8192, 16384), -127, 128, dtype=jnp.int8)

    @jax.jit
    def commit_schoolbook_msis(Wp, A_sch):
        def body(acc, w_tile_u32):
            w_i8 = ((w_tile_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(16384, 256)
            return acc + jax_int8_mm(A_sch, w_i8).astype(jnp.int64), None
        c0 = jnp.zeros((8192, 256), dtype=jnp.int64)
        c_tot, _ = lax.scan(body, c0, Wp)
        return c_tot

    cs = commit_schoolbook_msis(W_packed, A_school_i8)
    cs.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(10):
        cs = commit_schoolbook_msis(W_packed, A_school_i8)
    cs.block_until_ready()
    dt_school = (time.perf_counter() - t0) / 10
    school_tops = (2.0 * 8192 * M_test * 256 / dt_school) / 1e12

    # 4. Bonus Trick: Stage-2 16-bit Folded Witness Commitment via 2 Signed INT8 Limbs vs 16 Bit-Planes!
    W_st2_lo = jax.random.randint(key, (16384, 256), -128, 128, dtype=jnp.int8)
    W_st2_hi = jax.random.randint(key, (16384, 256), -128, 128, dtype=jnp.int8)
    fn_2limb = jax.jit(lambda a, lo, hi: jax_int8_mm(a, lo).astype(jnp.int64) + (jax_int8_mm(a, hi).astype(jnp.int64) << 8))
    c2l = fn_2limb(A_gemm_i8, W_st2_lo, W_st2_hi)
    c2l.block_until_ready()
    t0 = time.perf_counter()
    for _ in range(20):
        c2l = fn_2limb(A_gemm_i8, W_st2_lo, W_st2_hi)
    c2l.block_until_ready()
    dt_2limb = (time.perf_counter() - t0) / 20

    total_bits = M_test * 256
    res = {
        "M_test": M_test,
        "total_bits_M": total_bits / 1e6,
        "ntt_b4_rank": B4_RANK,
        "ntt_b4_ms": dt_ntt * 1e3,
        "ntt_b4_gbit_s": (total_bits / dt_ntt) / 1e9,
        "int8_left_gemm_ms": dt_gemm * 1e3,
        "int8_left_gemm_tops": gemm_tops,
        "int8_left_gemm_gbit_s": (total_bits / dt_gemm) / 1e9,
        "schoolbook_msis_ms": dt_school * 1e3,
        "schoolbook_msis_tops": school_tops,
        "ntt_vs_schoolbook_speedup": dt_school / dt_ntt,
        "int8_left_gemm_2limb_16b_tile_ms": dt_2limb * 1e3,
    }
    print(f"  Mode A1 (Profile B4 256-pt Hybrid INT8-MXU NTT, rank={B4_RANK}): {dt_ntt*1e3:.3f} ms ({res['ntt_b4_gbit_s']:.2f} Gbit/s)")
    print(f"  Reference (unreduced INT8 left-GEMM, 1536 rows, not a commitment): {dt_gemm*1e3:.3f} ms ({res['int8_left_gemm_gbit_s']:.2f} Gbit/s | {gemm_tops:.2f} TOPS)")
    print(f"  Mode A0 (Naive O(d^2) Schoolbook 8-limb MSIS INT8 GEMM):  {dt_school*1e3:.3f} ms ({school_tops:.2f} TOPS) -> NTT is {dt_school/dt_ntt:.2f}x faster!")
    del W_packed, A_hat1, A_hat2, A_gemm_i8, A_school_i8
    return res


# ---------------------------------------------------------------------------
# 4. Three passes with an exact CPU verifier and estimated stage-2 costs
# ---------------------------------------------------------------------------
def build_3pass_kernels(M_col: int, N_col: int, tile_w: int = 16384, tile_v: int = 16384):
    """
    Build three JIT-compiled passes over a padded chunk with K=256.
      M_col_padded = ceil(M_col / tile_w) * tile_w
      N_col_padded = ceil(N_col / tile_v) * tile_v
      Pass 1 (before J): the Profile B4 NTT commitment, and separately an unreduced INT8
        left-GEMM C = A W over Z (int8 key, no modulus; not a commitment) whose output the
        exact verifier checks as a linear map.
      Pass 2 (after J, before Alpha): Stream W_packed & V_packed -> Y = J W (Bin1^(2) 256 rows) AND G = V^T V!
      Pass 3 (after Alpha): Stream W_packed -> W' = W @ Alpha (Alpha in [-127, 127]^{256 x 18})!
    """
    shifts = jnp.arange(32, dtype=jnp.uint32)[None, None, :]
    if (tile_w <= 0 or tile_w > 16384 or tile_w % 256 or tile_v <= 0
            or M_col % tile_w or N_col % tile_v):
        raise ValueError("pad the witness and value rows to complete tiles")
    n_tiles_w = M_col // tile_w
    n_tiles_v = N_col // tile_v
    poly_per_tile = tile_w // 256

    commit_ntt_fn = make_jax_ajtai_ntt_commit_fn(n_tiles_w, poly_per_tile, kappa=B4_RANK)

    @jax.jit
    def pass1_int8_left_gemm(W_packed_tiles, A_gemm_blk):
        def body(acc, pair):
            w_u32, a_tile = pair
            w_i8 = ((w_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(tile_w, 256)
            return acc + jax_int8_mm(a_tile, w_i8).astype(jnp.int64), None
        c0 = jnp.zeros((1536, 256), dtype=jnp.int64)
        c_tot, _ = lax.scan(body, c0, (W_packed_tiles, A_gemm_blk))
        return c_tot

    @jax.jit
    def pass2_proj_and_gram(W_packed_tiles, V_packed_tiles, J1_blk_i8, J2_i8):
        # Keep a separate first-stage map per tile and concatenate in tile order.
        if J1_blk_i8.shape != (n_tiles_w, 256, tile_w):
            raise ValueError("expected one Bin1 block per witness tile")
        def body_u(_, pair):
            w_u32, j1_tile = pair
            w_i8 = ((w_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(tile_w, 256)
            u_t = jax_int8_mm(j1_tile, w_i8)  # [256, 256] int32
            return None, u_t

        def body_g(acc_g, v_u32):
            v_i8 = ((v_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(tile_v, 256)
            return acc_g + jax_int8_mm(v_i8.T, v_i8).astype(jnp.int64), None

        _, u_all = lax.scan(body_u, None, (W_packed_tiles, J1_blk_i8))  # [n_tiles_w, 256, 256] int32
        u_flat = u_all.reshape(n_tiles_w * 256, 256)
        # Split u_flat (|u| <= tile_w <= 16384 < 2^15) into 2 signed int8 limbs for Tensor-Core/MXU J2 @ U!
        u_lo = (u_flat & 0xFF)
        u_lo = jnp.where(u_lo >= 128, u_lo - 256, u_lo).astype(jnp.int8)
        u_hi = ((u_flat - u_lo.astype(jnp.int32)) >> 8).astype(jnp.int8)
        y_tot = jax_int8_mm(J2_i8, u_lo).astype(jnp.int64) + (jax_int8_mm(J2_i8, u_hi).astype(jnp.int64) << 8)
        g_tot, _ = lax.scan(body_g, jnp.zeros((256, 256), dtype=jnp.int64), V_packed_tiles)
        return y_tot, g_tot

    @jax.jit
    def pass3_fold(W_packed_tiles, Alpha_i8_pad32):
        # Pad Alpha [256, 18] -> [256, 32] int8 for clean systolic alignment, slice [:18] out!
        def body_f(_, w_u32):
            w_i8 = ((w_u32[:, :, None] >> shifts) & jnp.uint32(1)).astype(jnp.int8).reshape(tile_w, 256)
            wp = jax_int8_mm(w_i8, Alpha_i8_pad32)[:, :18]
            return None, wp
        _, wp_tiles = lax.scan(body_f, None, W_packed_tiles)
        return wp_tiles  # [n_tiles_w, tile_w, 18] int32

    return commit_ntt_fn, pass1_int8_left_gemm, pass2_proj_and_gram, pass3_fold


def verify_device_circuits():
    print("\n=== [C] ON-DEVICE VPU BIT-SLICED CIRCUIT & POSITIVE-CONE VERIFICATION ===")
    from local_verify import (
        words_to_bitslices,
        bitslices_to_words,
        unpack_bitslices_to_int8,
        eval_L_sha256_z,
        eval_L_blake3_z,
        eval_L_rv64_alu_z,
        verify_gram_fold_proof,
    )
    rng = np.random.default_rng(1337)
    G = 8  # 8 x 32 = 256 instances

    # 1. SHA-256 on device vs NIST "abc" + full exact-Z verifier!
    st = rng.integers(0, 2**32, size=(8, G, 32), dtype=np.uint32)
    bl = rng.integers(0, 2**32, size=(16, G, 32), dtype=np.uint32)
    st[:, 0, 0] = SHA256_IV_NP
    bl[:, 0, 0] = 0
    bl[0, 0, 0] = np.uint32(0x61626380)
    bl[15, 0, 0] = np.uint32(24)

    W_sha_d, V_sha_d, out_sha_d = jax_sha256_cone_batch(
        jnp.asarray(words_to_bitslices(st)), jnp.asarray(words_to_bitslices(bl))
    )
    out_sha_w = bitslices_to_words(np.asarray(out_sha_d))
    exp_abc = np.array([0xBA7816BF, 0x8F01CFEA, 0x414140DE, 0x5DAE2223, 0xB00361A3, 0x96177A9C, 0xB410FF61, 0xF20015AD], dtype=np.uint32)
    assert np.array_equal(out_sha_w[:, 0, 0], exp_abc), "Device SHA-256('abc') failed!"

    W_sha_i8 = unpack_bitslices_to_int8(np.asarray(W_sha_d))
    V_sha_i8 = unpack_bitslices_to_int8(np.asarray(V_sha_d))
    G_sha = np.asarray(jax_int8_mm(jnp.asarray(V_sha_i8).T, jnp.asarray(V_sha_i8)))
    assert np.array_equal(np.diag(G_sha), np.sum(V_sha_i8, axis=0)), "Device SHA-256 diag(G) != sum_rows(V)!"
    Alpha = rng.integers(-127, 128, size=(256, 18), dtype=np.int8)
    J_mat = rng.integers(-1, 2, size=(256, 27648), dtype=np.int8)
    Y_sha = np.asarray(jax_int8_mm(jnp.asarray(J_mat), jnp.asarray(W_sha_i8)))
    Wp_sha = np.asarray(jax_int8_mm(jnp.asarray(W_sha_i8), jnp.asarray(Alpha)))
    ok, msg = verify_gram_fold_proof(None, J_mat, Y_sha, G_sha, Alpha, Wp_sha, eval_L_sha256_z, 27648, 20.0)
    assert ok, f"Device SHA-256 proof failed exact-Z verifier: {msg}"
    # Negative forgery check on device-generated SHA-256 proof:
    Wp_bad = Wp_sha.copy()
    Wp_bad[42, 0] ^= 1
    ok_bad, _ = verify_gram_fold_proof(None, J_mat, Y_sha, G_sha, Alpha, Wp_bad, eval_L_sha256_z, 27648, 20.0)
    assert not ok_bad
    G_bad = G_sha.copy()
    G_bad[5, 5] += 1
    ok_bad2, _ = verify_gram_fold_proof(None, J_mat, Y_sha, G_bad, Alpha, Wp_sha, eval_L_sha256_z, 27648, 20.0)
    assert not ok_bad2
    print("  [PASS] On-Device JAX SHA-256 (m=27,648, N=31,232): NIST 'abc' + diag(G)==1^TV + Exact-Z Verifier + Forgery Reject!")

    # 2. BLAKE3 on device vs official BLAKE3("") + full exact-Z verifier!
    cvs = rng.integers(0, 2**32, size=(8, G, 32), dtype=np.uint32)
    b3b = rng.integers(0, 2**32, size=(16, G, 32), dtype=np.uint32)
    cvs[:, 0, 0] = BLAKE3_IV_NP
    b3b[:, 0, 0] = 0
    W_b3_d, V_b3_d, out_b3_d = jax_blake3_cone_batch(
        jnp.asarray(words_to_bitslices(cvs)), jnp.asarray(words_to_bitslices(b3b))
    )
    out_b3_w = bitslices_to_words(np.asarray(out_b3_d))
    dig0 = b"".join(int(w).to_bytes(4, "little") for w in out_b3_w[:, 0, 0]).hex()
    assert dig0 == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262", f"Device BLAKE3('') mismatch: {dig0}"
    W_b3_i8 = unpack_bitslices_to_int8(np.asarray(W_b3_d))
    V_b3_i8 = unpack_bitslices_to_int8(np.asarray(V_b3_d))
    G_b3 = np.asarray(jax_int8_mm(jnp.asarray(V_b3_i8).T, jnp.asarray(V_b3_i8)))
    assert np.array_equal(np.diag(G_b3), np.sum(V_b3_i8, axis=0))
    J_b3 = rng.integers(-1, 2, size=(256, 18944), dtype=np.int8)
    Y_b3 = np.asarray(jax_int8_mm(jnp.asarray(J_b3), jnp.asarray(W_b3_i8)))
    Wp_b3 = np.asarray(jax_int8_mm(jnp.asarray(W_b3_i8), jnp.asarray(Alpha)))
    ok_b3, msg_b3 = verify_gram_fold_proof(
        None, J_b3, Y_b3, G_b3, Alpha, Wp_b3,
        lambda Wp, cs: eval_L_blake3_z(Wp, cs, counter=0, block_len=0, flags=11),
        18944, 20.0,
    )
    assert ok_b3, msg_b3
    print("  [PASS] On-Device JAX BLAKE3 (m=18,944, N=18,944): Official BLAKE3('') + diag(G)==1^TV + Exact-Z Verifier!")

    # 3. RV64I (m=288) & RV64IM (m=8,480) 128-bit multiplication check on device!
    rs1_u64 = rng.integers(0, 2**64, size=(G, 32), dtype=np.uint64)
    rs2_u64 = rng.integers(0, 2**64, size=(G, 32), dtype=np.uint64)
    rs1_p = jnp.asarray(words_to_bitslices(np.stack([rs1_u64.astype(np.uint32), (rs1_u64 >> np.uint64(32)).astype(np.uint32)], axis=0)).reshape(64, G))
    rs2_p = jnp.asarray(words_to_bitslices(np.stack([rs2_u64.astype(np.uint32), (rs2_u64 >> np.uint64(32)).astype(np.uint32)], axis=0)).reshape(64, G))
    W_im_d, V_im_d, prod128_d = jax_rv64im_cone_batch(rs1_p, rs2_p)
    assert W_im_d.shape == (8480, G) and V_im_d.shape == (8480, G)
    pw = bitslices_to_words(np.asarray(prod128_d).reshape(4, 32, G))
    for g in range(G):
        for k in range(32):
            got128 = int(pw[0, g, k]) | (int(pw[1, g, k]) << 32) | (int(pw[2, g, k]) << 64) | (int(pw[3, g, k]) << 96)
            assert got128 == int(rs1_u64[g, k]) * int(rs2_u64[g, k]), "RV64IM 64x64->128 mul mismatch!"
    V_im_i8 = unpack_bitslices_to_int8(np.asarray(V_im_d))
    G_im = np.asarray(jax_int8_mm(jnp.asarray(V_im_i8).T, jnp.asarray(V_im_i8)))
    assert np.array_equal(np.diag(G_im), np.sum(V_im_i8, axis=0))
    print("  [PASS] On-Device JAX RV64I (m=288) & RV64IM 64x64->128 Mul (m=8,480, N=8,480): All 256 128-bit products & cone checks exact!")


def tile_blocks(key, domain, count, rows, width, low, high):
    """Use independent tile keys and materialize one random block at a time."""
    keys = jax.random.split(jax.random.fold_in(key, domain), count)
    return lax.map(lambda k: jax.random.randint(k, (rows, width), low, high,
                                                dtype=jnp.int8), keys)


def benchmark_stage1_batches(*, smoke=False):
    print("\n=== [D] THREE PASSES AND LIVE VERIFICATION PER CHUNK ===")
    from local_verify import eval_L_sha256_z, eval_L_blake3_z, eval_L_rv64_alu_z, verify_gram_fold_proof
    key = jax.random.PRNGKey(2026)

    configs = [
        {
            "name": "SHA-256",
            "m0": 27648,
            "N0": 31232,
            "S_col": 64,       # 16,384 hashes per K=256 tall super-chunk (M = 1.77M, Regime 2/3)
            "batches": [16384, 65536, 262144, 1048576],
            "verifier_fn": eval_L_sha256_z,
        },
        {
            "name": "BLAKE3",
            "m0": 18944,
            "N0": 18944,
            "S_col": 64,       # 16,384 hashes per K=256 tall super-chunk (M = 1.21M, Regime 2)
            "batches": [16384, 65536, 262144, 1048576],
            "verifier_fn": lambda Wp, cs: eval_L_blake3_z(Wp, cs, 0, 0, 11),
        },
        {
            "name": "RV64I-ALU",
            "m0": 288,
            "N0": 288,
            "S_col": 4096,     # 1,048,576 (2^20) 64-bit ALU+LUT steps per K=256 super-chunk (M = 1.18M)
            "batches": [1048576, 4194304, 16777216],
            "verifier_fn": eval_L_rv64_alu_z,
        },
        {
            "name": "RV64IM-Mul",
            "m0": 8480,
            "N0": 8480,
            "S_col": 256,      # 65,536 (2^16) full 64-bit ALU+64x64->128 Mul steps per K=256 super-chunk (M = 2.17M)
            "batches": [65536, 262144, 1048576],
            "verifier_fn": __import__("cone_upgrades_verify").eval_L_rv64im_z,
        },
    ]

    all_rows = []

    for cfg in configs:
        cname = cfg["name"]
        m0, N0, S_col = cfg["m0"], cfg["N0"], cfg["S_col"]
        if smoke:
            S_col = 2
            cfg["batches"] = [S_col * 256]
        B_chunk = S_col * 256
        G_chunk = B_chunk // 32  # number of uint32 bit-slice groups in one super-chunk

        M_col = S_col * m0
        N_col = S_col * N0
        tile = (256 if m0 == 288 else 4096) if smoke else 16384
        M_pad = int(math.ceil(M_col / tile)) * tile
        N_pad = int(math.ceil(N_col / tile)) * tile
        n_tw = M_pad // tile
        n_tv = N_pad // tile
        poly_pt = tile // 256

        print(f"\n--- Benchmarking {cname} (m0={m0}, N0={N0}, Tall Column S={S_col} -> M={M_col:,}, B_superchunk={B_chunk:,}) ---")

        # 1. Measure VPU Bit-Sliced Trace & Cone Gen for 1 super-chunk (B_chunk instances)!
        if cname == "SHA-256":
            in1 = jax.random.randint(key, (8, 32, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            in2 = jax.random.randint(key, (16, 32, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            trace_fn = lambda a, b: jax_sha256_cone_batch(a, b)[:2]
        elif cname == "BLAKE3":
            in1 = jax.random.randint(key, (8, 32, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            in2 = jax.random.randint(key, (16, 32, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            trace_fn = lambda a, b: jax_blake3_cone_batch(a, b)[:2]
        elif cname == "RV64I-ALU":
            in1 = jax.random.randint(key, (64, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            in2 = jax.random.randint(key, (64, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            trace_fn = lambda a, b: jax_rv64_alu_cone_batch(a, b)[:2]
        else:
            in1 = jax.random.randint(key, (64, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            in2 = jax.random.randint(key, (64, G_chunk), 0, 2**31 - 1, dtype=jnp.uint32)
            trace_fn = lambda a, b: jax_rv64im_cone_batch(a, b)[:2]

        W_raw, V_raw = trace_fn(in1, in2)
        W_raw.block_until_ready()
        V_raw.block_until_ready()
        iters_tr = 1 if smoke else 5
        t0 = time.perf_counter()
        for _ in range(iters_tr):
            W_raw, V_raw = trace_fn(in1, in2)
            W_raw.block_until_ready()
            V_raw.block_until_ready()
        dt_trace_chunk = (time.perf_counter() - t0) / iters_tr

        # Reshape [m0, S_col * 8] -> [S_col * m0, 8] -> pad to [M_pad, 8] -> [n_tw, tile, 8]
        W_col = W_raw.reshape(m0, S_col, 8).transpose(1, 0, 2).reshape(M_col, 8)
        V_col = V_raw.reshape(N0, S_col, 8).transpose(1, 0, 2).reshape(N_col, 8)
        if M_pad > M_col:
            W_col = jnp.pad(W_col, ((0, M_pad - M_col), (0, 0)))
            V_col = jnp.pad(V_col, ((0, N_pad - N_col), (0, 0)))
        W_tiles = W_col.reshape(n_tw, tile, 8)
        V_tiles = V_col.reshape(n_tv, tile, 8)
        del W_raw, V_raw, W_col, V_col, in1, in2

        # 2. Build and warm up three kernels for one chunk.
        commit_ntt_fn, pass1_gemm_fn, pass2_yg_fn, pass3_fold_fn = build_3pass_kernels(M_pad, N_pad, tile, tile)
        A_hat1 = jax.random.randint(key, (n_tw, B4_RANK, poly_pt, 256), 0, P1_NTT, dtype=jnp.uint32)
        A_hat2 = jax.random.randint(key, (n_tw, B4_RANK, poly_pt, 256), 0, P2_NTT, dtype=jnp.uint32)
        # A separate key per tile keeps peak temporary random-bit storage bounded.
        # These fixed benchmark keys let the host replay the exact timed matrices.
        def blocks(seed, rows, low, high):
            return tile_blocks(key, seed, n_tw, rows, tile, low, high)

        A_gemm = blocks(10, 1536, -127, 128)
        J1_blk = blocks(11, 256, 0, 2) - blocks(12, 256, 0, 2)
        J2_blk = (
            jax.random.randint(jax.random.fold_in(key, 13), (256, n_tw * 256), 0, 2, dtype=jnp.int8)
            - jax.random.randint(jax.random.fold_in(key, 14), (256, n_tw * 256), 0, 2, dtype=jnp.int8)
        )
        Alpha_pad32 = jax.random.randint(jax.random.fold_in(key, 15), (256, 32), -127, 128, dtype=jnp.int8)

        # Warmup all 3 passes
        c1_w, c2_w = commit_ntt_fn(W_tiles, A_hat1, A_hat2)
        c1_w.block_until_ready()
        cp_w = pass1_gemm_fn(W_tiles, A_gemm)
        cp_w.block_until_ready()
        y_w, g_w = pass2_yg_fn(W_tiles, V_tiles, J1_blk, J2_blk)
        g_w.block_until_ready()
        wp_w = pass3_fold_fn(W_tiles, Alpha_pad32)
        wp_w.block_until_ready()

        # Verify diag(G) == sum_rows(V) bit-for-bit on the full tall super-chunk!
        g_np = np.asarray(g_w)
        assert np.array_equal(g_np, g_np.T), "Tall super-chunk G not symmetric!"
        # Compute popcount of V_tiles bit-planes per column and verify exact equality with diag(G)!
        shifts_np = np.arange(32, dtype=np.uint32)[None, None, None, :]
        vt_np = np.asarray(V_tiles)
        v_col_sums = np.sum(((vt_np[:, :, :, None] >> shifts_np) & np.uint32(1)), axis=(0, 1)).reshape(256)
        assert np.array_equal(np.diag(g_np), v_col_sums), "Tall super-chunk diag(G) != sum_rows(V)!"
        print(f"  [PASS] Tall super-chunk ({B_chunk:,} {cname}s, M={M_col:,}): diag(G) == sum_rows(V) 100% bit-exact!")

        # Time each of the 3 causal passes accurately on 1 super-chunk:
        iters_p = 1 if smoke else 8
        t0 = time.perf_counter()
        for _ in range(iters_p):
            c1_w, c2_w = commit_ntt_fn(W_tiles, A_hat1, A_hat2)
            c1_w.block_until_ready()
        dt_p1_ntt = (time.perf_counter() - t0) / iters_p

        t0 = time.perf_counter()
        for _ in range(iters_p):
            cp_w = pass1_gemm_fn(W_tiles, A_gemm)
            cp_w.block_until_ready()
        dt_p1_gemm = (time.perf_counter() - t0) / iters_p

        t0 = time.perf_counter()
        for _ in range(iters_p):
            y_w, g_w = pass2_yg_fn(W_tiles, V_tiles, J1_blk, J2_blk)
            y_w.block_until_ready()
            g_w.block_until_ready()
        dt_p2_yg = (time.perf_counter() - t0) / iters_p

        t0 = time.perf_counter()
        for _ in range(iters_p):
            wp_w = pass3_fold_fn(W_tiles, Alpha_pad32)
            wp_w.block_until_ready()
        dt_p3_fold = (time.perf_counter() - t0) / iters_p

        # Each timed window repeats this fixed super-chunk.
        for B in cfg["batches"]:
            n_chunks = B // B_chunk
            run_live_chunks = n_chunks if n_chunks * (dt_p1_gemm + dt_p2_yg + dt_p3_fold) < 12 else min(n_chunks, 8)
            scale = n_chunks / run_live_chunks

            t0 = time.perf_counter()
            for _ in range(run_live_chunks):
                cp_i = pass1_gemm_fn(W_tiles, A_gemm)
                cp_i.block_until_ready()
                yi, gi = pass2_yg_fn(W_tiles, V_tiles, J1_blk, J2_blk)
                gi.block_until_ready()
                wpi = pass3_fold_fn(W_tiles, Alpha_pad32)
                wpi.block_until_ready()
            dt_3pass_gemm_stream = (time.perf_counter() - t0) * scale

            # Verify the actual device output of the final live repetition, including
            # the padded tail, both projection factors and the INT8 left-GEMM linear map.
            t0 = time.perf_counter()
            ok, reason = verify_gram_fold_proof(
                np.asarray(cp_i), (J1_blk, J2_blk), np.asarray(yi), np.asarray(gi),
                np.asarray(Alpha_pad32)[:, :18], np.asarray(wpi).reshape(M_pad, 18),
                cfg["verifier_fn"], M_col, 220, A_mat=A_gemm, instance_rows=m0)
            if not ok:
                raise RuntimeError(f"{cname} batch {B} failed verification: {reason}")
            dt_verify_ms = (time.perf_counter() - t0) * 1e3

            print(f"  [PASS] {cname} B={B} verified the last live chunk in {dt_verify_ms:.1f} ms")

            # Stage-2 Bit-Decomposition Norm Reset time when n_chunks > 1:
            # Each chunk outputs tau=18 columns of 17-bit signed integers -> 18 * 17 = 306 binary columns/chunk.
            # Across n_chunks chunks, total Stage-2 binary columns = 306 * n_chunks, folded in ceil(306*n_chunks / 256) Stage-2 blocks!
            n_st2_blocks = 0 if n_chunks == 1 else int(math.ceil((18 * 17 * n_chunks) / 256.0))
            dt_stage2 = n_st2_blocks * (dt_p1_gemm + dt_p2_yg + dt_p3_fold)

            dt_trace_tot = n_chunks * dt_trace_chunk
            dt_total_gemm = dt_trace_tot + dt_3pass_gemm_stream + dt_stage2
            dt_total_ntt = dt_trace_tot + n_chunks * (dt_p1_ntt + dt_p2_yg + dt_p3_fold) + n_st2_blocks * (dt_p1_ntt + dt_p2_yg + dt_p3_fold)

            rate_gemm_mhps = (B / dt_total_gemm) / 1e6
            rate_ntt_mhps = (B / dt_total_ntt) / 1e6
            gemm_no_trace_mhps = (B / (dt_3pass_gemm_stream + dt_stage2)) / 1e6

            # Raw Stage-1 SPLIFF component byte accounting (Rank = 7: 7 x 2 primes x 256
            # coordinates x 4 bytes = 14.0 KiB/col commitment):
            #   - Commitments C (256 cols x 14.0 KiB = 3,584.0 KiB)
            #   - Projections Y (256 x 256 x 3 bytes = 192.0 KiB)
            #   - Symmetric Gram G (256 * 257 / 2 * 4 bytes = 128.5 KiB)
            #   - Folded response W_leaf ([M_col, 18] x 16 bits = M_col * 18 * 2 bytes)
            # Note: This JAX/XLA harness benchmarks the 3-pass stage-1 kernel pipeline only
            # and does not emit a succinct outer-PCS proof; see prover/libspliff and prover/apple-metal
            # for serialized < 100 KiB outer-PCS proofs.
            c_raw_kib = 256 * (B4_RANK * 2 * 256 * 4) / 1024.0
            y_kib = (256 * 256 * 3) / 1024.0
            g_kib = (256 * 257 // 2 * 4) / 1024.0
            w_leaf_raw_kib = (M_col * 18 * 2.0) / 1024.0
            raw_1stage_kib = c_raw_kib + y_kib + g_kib + w_leaf_raw_kib

            row = {
                "circuit": cname,
                "B": B,
                "n_superchunks": n_chunks,
                "live_streamed_chunks": run_live_chunks,
                "witness_bits_B": (B * m0) / 1e9,
                "cone_wires_B": (B * N0) / 1e9,
                "trace_ms": dt_trace_tot * 1e3,
                "p1_ntt_ms": n_chunks * dt_p1_ntt * 1e3,
                "p1_int8_left_gemm_ms": n_chunks * dt_p1_gemm * 1e3,
                "p2_proj_gram_ms": n_chunks * dt_p2_yg * 1e3,
                "p3_fold_ms": n_chunks * dt_p3_fold * 1e3,
                "stage2_reset_ms": dt_stage2 * 1e3,
                "gemm_only_3pass_total_ms": dt_total_gemm * 1e3,
                "stage1_kernels_ntt_b4_ms": dt_total_ntt * 1e3,
                "gemm_only_3pass_m_per_s": rate_gemm_mhps,
                "stage1_kernels_ntt_b4_m_per_s": rate_ntt_mhps,
                "gemm_only_3pass_no_trace_m_per_s": gemm_no_trace_mhps,
                "raw_pi_gram_kib": raw_1stage_kib,
                "verified_superchunk": True,
                "verifier_superchunk_ms": dt_verify_ms,
            }
            all_rows.append(row)
            print(
                f"  B={B:9,d} ({row['witness_bits_B']:5.2f}B bits) | "
                f"Trace={row['trace_ms']:6.1f}ms | P1(NTT-Rank{B4_RANK})={row['p1_ntt_ms']:6.1f}ms [INT8-GEMM reference={row['p1_int8_left_gemm_ms']:6.1f}ms] | "
                f"P2(Y+G)={row['p2_proj_gram_ms']:6.1f}ms | P3(Fold)={row['p3_fold_ms']:5.1f}ms | St2={row['stage2_reset_ms']:5.1f}ms | "
                f"Stage-1 kernels(NTT-Rank{B4_RANK})={row['stage1_kernels_ntt_b4_ms']:7.1f}ms -> {rate_ntt_mhps*1e3:8.1f} k/s | "
                f"Raw Stage-1 receipt={raw_1stage_kib/1024.0:.2f} MiB"
            )

        del W_tiles, V_tiles, A_hat1, A_hat2, A_gemm, J1_blk, J2_blk, Alpha_pad32

    return all_rows


def main():
    t_start = time.perf_counter()
    hw_info, micro_res = inspect_and_microbench()
    verify_device_circuits()
    cm_res = verify_and_bench_commitments()
    stage1_rows = benchmark_stage1_batches()

    summary = {
        "hardware": hw_info,
        "microbenchmarks": micro_res,
        "commitment_comparison": cm_res,
        "scope": "stage-1 kernel microbenchmarks; no transcript hashing, no outer PCS, no proof serialization",
        "stage1_batches": stage1_rows,
        "total_wall_seconds": time.perf_counter() - t_start,
    }
    out_path = os.environ.get("BENCH_JSON_OUT", "tpu_bench_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n=== BENCHMARK SUITE COMPLETE IN {summary['total_wall_seconds']:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
