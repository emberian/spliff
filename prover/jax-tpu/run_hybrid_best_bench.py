#!/usr/bin/env python3
"""
Stage-1 kernel microbenchmarks on a hosted notebook GPU (cublasLt INT8 path).

Timed kernels:
  - Trace and positive-cone generation: warp-ballot CUDA kernels from libcone_tc.so
      * SHA-256, unpruned cone (m = 27,648, N = 31,232) and pruned cone
        (N = 27,648; the 112 c2 words are gathered out on the GPU after the trace)
      * BLAKE3 (m = N = 18,944)
  - uint32 -> int8 tile unpack + torch._int_mm (cublasLt) for the projection Y = J W,
    the Gram G = V^T V and the fold W' = W Alpha
  - An INT8 left-GEMM A W over Z with an int8 key and no modular reduction. It has
    the shape of a pass-1 product but is NOT a commitment: this script runs no
    Ajtai/SIS commitment at all.
  - One 21-round F_{q^3} sumcheck fold kernel on random tensors with fixed challenges
    (kernel throughput only; it is not bound to any transcript).

Not measured here: any commitment, any outer PCS, any proof serialization. The script
therefore reports no proof size and no end-to-end prover rate.
"""

import ctypes
import json
import subprocess
import time
import numpy as np
import torch

from cone_upgrades_verify import (
    SHA256_PRUNED_KEEP_WORDS,
    prune_sha256_cone_31232_to_27648,
    eval_L_sha256_pruned27648_z,
)
from local_verify import verify_gram_fold_proof

UNPACK_CU_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

// Ultra-fast coalesced uint32 -> int8 tile unpacker:
// Input:  src_u32 [T_rows, 8] uint32 (512 KiB for T_rows = 16,384)
// Output: dst_i8  [T_rows, 256] int8  (4.0 MiB scratch buffer reused across all tiles!)
// Each thread unpacks 1 uint32 word into 32 int8 bytes via TWO 16-byte int4 stores!
__global__ void unpack_tile_u32_to_i8_kernel(
    const uint32_t* __restrict__ src_u32,
    int8_t* __restrict__ dst_i8,
    int total_words
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;
    uint32_t w = src_u32[idx];
    uint8_t buf[32];
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        buf[b] = (uint8_t)((w >> b) & 1u);
    }
    int4* out4 = reinterpret_cast<int4*>(dst_i8 + ((size_t)idx << 5));
    const int4* in4 = reinterpret_cast<const int4*>(buf);
    out4[0] = in4[0];
    out4[1] = in4[1];
}

// Fast GPU F_{q^3} (q = 2^61 - 1, X^3 - g) round reduction & fold for 21-round outer leaf sumcheck!
__device__ __forceinline__ uint64_t add_q61(uint64_t a, uint64_t b) {
    const uint64_t M = (1ULL << 61) - 1ULL;
    uint64_t s = a + b;
    s = (s & M) + (s >> 61);
    return (s == M) ? 0ULL : s;
}

__device__ __forceinline__ uint64_t sub_q61(uint64_t a, uint64_t b) {
    const uint64_t M = (1ULL << 61) - 1ULL;
    return add_q61(a, M - b);
}

__device__ __forceinline__ uint64_t mul_q61_dev(uint64_t a, uint64_t b) {
    const uint64_t M = (1ULL << 61) - 1ULL;
    unsigned __int128 prod = (unsigned __int128)a * (unsigned __int128)b;
    uint64_t lo = (uint64_t)prod & M;
    uint64_t hi = (uint64_t)(prod >> 61);
    uint64_t s = lo + hi;
    s = (s & M) + (s >> 61);
    return (s == M) ? 0ULL : s;
}

__global__ void fq3_sumcheck_round_kernel(
    const uint64_t* __restrict__ u_in,  // [2 * half, 3]
    const uint64_t* __restrict__ v_in,  // [2 * half, 3]
    uint64_t* __restrict__ u_out,       // [half, 3]
    uint64_t* __restrict__ v_out,       // [half, 3]
    unsigned long long* __restrict__ poly_evals, // [3_pts, 3_coords] (t = 0, 1, 2)
    uint64_t r0, uint64_t r1, uint64_t r2,
    uint64_t g_noncube,
    int half
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t p0_0 = 0, p0_1 = 0, p0_2 = 0;
    uint64_t p1_0 = 0, p1_1 = 0, p1_2 = 0;
    uint64_t p2_0 = 0, p2_1 = 0, p2_2 = 0;

    if (i < half) {
        uint64_t ua0 = u_in[i * 3 + 0], ua1 = u_in[i * 3 + 1], ua2 = u_in[i * 3 + 2];
        uint64_t ub0 = u_in[(i + half) * 3 + 0], ub1 = u_in[(i + half) * 3 + 1], ub2 = u_in[(i + half) * 3 + 2];
        uint64_t va0 = v_in[i * 3 + 0], va1 = v_in[i * 3 + 1], va2 = v_in[i * 3 + 2];
        uint64_t vb0 = v_in[(i + half) * 3 + 0], vb1 = v_in[(i + half) * 3 + 1], vb2 = v_in[(i + half) * 3 + 2];

        #define FQ3_MUL(A0,A1,A2, B0,B1,B2, C0,C1,C2) do { \
            uint64_t m00 = mul_q61_dev(A0, B0), m11 = mul_q61_dev(A1, B1), m22 = mul_q61_dev(A2, B2); \
            uint64_t m01 = add_q61(mul_q61_dev(A0, B1), mul_q61_dev(A1, B0)); \
            uint64_t m02 = add_q61(mul_q61_dev(A0, B2), mul_q61_dev(A2, B0)); \
            uint64_t m12 = add_q61(mul_q61_dev(A1, B2), mul_q61_dev(A2, B1)); \
            C0 = add_q61(m00, mul_q61_dev(m12, g_noncube)); \
            C1 = add_q61(m01, mul_q61_dev(m22, g_noncube)); \
            C2 = add_q61(m02, m11); \
        } while(0)

        FQ3_MUL(ua0,ua1,ua2, va0,va1,va2, p0_0,p0_1,p0_2);
        FQ3_MUL(ub0,ub1,ub2, vb0,vb1,vb2, p1_0,p1_1,p1_2);

        uint64_t du0 = sub_q61(ub0, ua0), du1 = sub_q61(ub1, ua1), du2 = sub_q61(ub2, ua2);
        uint64_t dv0 = sub_q61(vb0, va0), dv1 = sub_q61(vb1, va1), dv2 = sub_q61(vb2, va2);
        uint64_t u2_0 = add_q61(ub0, du0), u2_1 = add_q61(ub1, du1), u2_2 = add_q61(ub2, du2);
        uint64_t v2_0 = add_q61(vb0, dv0), v2_1 = add_q61(vb1, dv1), v2_2 = add_q61(vb2, dv2);
        FQ3_MUL(u2_0,u2_1,u2_2, v2_0,v2_1,v2_2, p2_0,p2_1,p2_2);

        uint64_t rdu0, rdu1, rdu2, rdv0, rdv1, rdv2;
        FQ3_MUL(r0,r1,r2, du0,du1,du2, rdu0,rdu1,rdu2);
        FQ3_MUL(r0,r1,r2, dv0,dv1,dv2, rdv0,rdv1,rdv2);
        u_out[i * 3 + 0] = add_q61(ua0, rdu0);
        u_out[i * 3 + 1] = add_q61(ua1, rdu1);
        u_out[i * 3 + 2] = add_q61(ua2, rdu2);
        v_out[i * 3 + 0] = add_q61(va0, rdv0);
        v_out[i * 3 + 1] = add_q61(va1, rdv1);
        v_out[i * 3 + 2] = add_q61(va2, rdv2);
        #undef FQ3_MUL
    }
    // Block reduction into shared memory -> 1 atomicAdd per block (note sum of 256 61-bit values: reduce mod Q61 in warp!)
    for (int off = 16; off > 0; off >>= 1) {
        p0_0 = add_q61(p0_0, __shfl_down_sync(0xFFFFFFFFu, p0_0, off));
        p0_1 = add_q61(p0_1, __shfl_down_sync(0xFFFFFFFFu, p0_1, off));
        p0_2 = add_q61(p0_2, __shfl_down_sync(0xFFFFFFFFu, p0_2, off));
        p1_0 = add_q61(p1_0, __shfl_down_sync(0xFFFFFFFFu, p1_0, off));
        p1_1 = add_q61(p1_1, __shfl_down_sync(0xFFFFFFFFu, p1_1, off));
        p1_2 = add_q61(p1_2, __shfl_down_sync(0xFFFFFFFFu, p1_2, off));
        p2_0 = add_q61(p2_0, __shfl_down_sync(0xFFFFFFFFu, p2_0, off));
        p2_1 = add_q61(p2_1, __shfl_down_sync(0xFFFFFFFFu, p2_1, off));
        p2_2 = add_q61(p2_2, __shfl_down_sync(0xFFFFFFFFu, p2_2, off));
    }
    if ((threadIdx.x & 31) == 0 && i < half) {
        // Note: atomicAdd mod 2^64 wraps if > 8 sums exceed 2^64; keep values >> 8 or use simple CAS?
        // Actually: max blocks for half = 2^20 with 256 threads/blk is 4096 blocks (32768 warps),
        // 32768 * 2^61 > 2^64, so split 61b into lo32 + hi29 across 2 accumulators, which cannot wrap 2^64.
        atomicAdd(&poly_evals[0], (unsigned long long)(p0_0 & 0xFFFFFFFFULL));
        atomicAdd(&poly_evals[1], (unsigned long long)(p0_0 >> 32));
        atomicAdd(&poly_evals[2], (unsigned long long)(p0_1 & 0xFFFFFFFFULL));
        atomicAdd(&poly_evals[3], (unsigned long long)(p0_1 >> 32));
        atomicAdd(&poly_evals[4], (unsigned long long)(p0_2 & 0xFFFFFFFFULL));
        atomicAdd(&poly_evals[5], (unsigned long long)(p0_2 >> 32));
        atomicAdd(&poly_evals[6], (unsigned long long)(p1_0 & 0xFFFFFFFFULL));
        atomicAdd(&poly_evals[7], (unsigned long long)(p1_0 >> 32));
        atomicAdd(&poly_evals[8], (unsigned long long)(p2_0 & 0xFFFFFFFFULL));
        atomicAdd(&poly_evals[9], (unsigned long long)(p2_0 >> 32));
    }
}

extern "C" {
void launch_unpack_u32_to_i8(const uint32_t* src, int8_t* dst, int total_words, cudaStream_t stream) {
    int blks = (total_words + 255) / 256;
    unpack_tile_u32_to_i8_kernel<<<blks, 256, 0, stream>>>(src, dst, total_words);
}

void launch_fq3_sumcheck_round(
    const uint64_t* u_in, const uint64_t* v_in, uint64_t* u_out, uint64_t* v_out,
    unsigned long long* poly_evals, uint64_t r0, uint64_t r1, uint64_t r2, uint64_t g, int half, cudaStream_t stream
) {
    int blks = (half + 255) / 256;
    fq3_sumcheck_round_kernel<<<blks, 256, 0, stream>>>(u_in, v_in, u_out, v_out, poly_evals, r0, r1, r2, g, half);
}
}
"""


def main():
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    with open("/content/unpack_ext.cu", "w") as f:
        f.write(UNPACK_CU_SRC)
    subprocess.run(
        ["nvcc", "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC", "/content/unpack_ext.cu", "-o", "/content/libunpack_ext.so"],
        check=True,
    )
    ext = ctypes.CDLL("/content/libunpack_ext.so")
    ext.launch_unpack_u32_to_i8.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    ext.launch_fq3_sumcheck_round.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p,
    ]

    lib = ctypes.CDLL("/content/libcone_tc.so")
    lib.launch_sha256_warp_tall_cone.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_blake3_warp_tall_cone.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]

    print(f"=== WARP-BALLOT + CUBLASLT INT8 STAGE-1 KERNEL MICROBENCHMARKS ({torch.cuda.get_device_name(0)}) ===")

    # 1. Throughput of 21 F_{q^3} degree-2 sumcheck fold rounds on random tensors of
    #    2^21 entries, with fixed challenges.
    d_u0 = torch.randint(0, (1 << 60), (1 << 21, 3), dtype=torch.int64, device="cuda")
    d_v0 = torch.randint(0, (1 << 60), (1 << 21, 3), dtype=torch.int64, device="cuda")
    d_u1 = torch.empty_like(d_u0)
    d_v1 = torch.empty_like(d_v0)
    d_pe = torch.zeros((16,), dtype=torch.int64, device="cuda")

    def run_gpu_sumcheck_21():
        cu, cv, nu, nv = d_u0, d_v0, d_u1, d_v1
        half = 1 << 20
        for _ in range(21):
            ext.launch_fq3_sumcheck_round(
                cu.data_ptr(), cv.data_ptr(), nu.data_ptr(), nv.data_ptr(), d_pe.data_ptr(),
                1234567, 89101112, 13141516, 2, half, None,
            )
            cu, nu = nu, cu
            cv, nv = nv, cv
            half >>= 1

    for _ in range(5):
        run_gpu_sumcheck_21()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        run_gpu_sumcheck_21()
    torch.cuda.synchronize()
    dt_sc21_gpu_ms = ((time.perf_counter() - t0) / 20) * 1e3
    print(f"  21 F_{{q^3}} degree-2 sumcheck fold rounds, 2^21 random entries, fixed challenges: {dt_sc21_gpu_ms:.3f} ms")

    # 2. Verify and time the uint32 -> int8 unpack + torch._int_mm (cublasLt) kernels.
    T_tile = 65536  # 65536 x 256 = 16.0 MiB int8 scratch tile
    d_scratch_i8 = torch.empty((T_tile, 256), dtype=torch.int8, device="cuda")
    d_A_gemm = torch.randint(-127, 127, (1536, T_tile), dtype=torch.int8, device="cuda")
    d_J_blk = torch.randint(-1, 2, (256, T_tile), dtype=torch.int8, device="cuda")
    # torch._int_mm(A [M, K], B [K, N]) wants B column-major. The scratch tile is
    # [T, 256] row-major, so the right operand is passed as .t().contiguous().t().

    def pass1_int8_left_gemm(d_W_packed, M_rows):
        # A W over Z with an int8 key: no modulus, the same key columns for every
        # tile. A GEMM of the pass-1 shape, not a commitment.
        acc = torch.zeros((1536, 256), dtype=torch.int64, device="cuda")
        for r0 in range(0, M_rows, T_tile):
            rem = min(T_tile, M_rows - r0)
            ext.launch_unpack_u32_to_i8(d_W_packed[r0 : r0 + rem].data_ptr(), d_scratch_i8.data_ptr(), rem * 8, None)
            w_sub = d_scratch_i8[:rem]
            w_col = w_sub.t().contiguous().t()
            acc += torch._int_mm(d_A_gemm[:, :rem], w_col)
        return acc

    def pass2_yg_cublas(d_W_packed, M_rows, d_V_packed, N_rows):
        y_acc = torch.zeros((256, 256), dtype=torch.int64, device="cuda")
        g_acc = torch.zeros((256, 256), dtype=torch.int64, device="cuda")
        for r0 in range(0, M_rows, T_tile):
            rem = min(T_tile, M_rows - r0)
            ext.launch_unpack_u32_to_i8(d_W_packed[r0 : r0 + rem].data_ptr(), d_scratch_i8.data_ptr(), rem * 8, None)
            w_col = d_scratch_i8[:rem].t().contiguous().t()
            y_acc += torch._int_mm(d_J_blk[:, :rem], w_col)
        for r0 in range(0, N_rows, T_tile):
            rem = min(T_tile, N_rows - r0)
            ext.launch_unpack_u32_to_i8(d_V_packed[r0 : r0 + rem].data_ptr(), d_scratch_i8.data_ptr(), rem * 8, None)
            vt_row = d_scratch_i8[:rem].t().contiguous()  # [256, rem] row-major
            g_acc += torch._int_mm(vt_row, vt_row.t())    # vt_row.t() is already [rem, 256] column-major
        return y_acc, g_acc

    d_Alpha32_row = torch.randint(-127, 128, (32, 256), dtype=torch.int8, device="cuda")  # .t() is [256, 32] col-major!

    def pass3_fold_cublas(d_W_packed, M_rows, d_Wp_out32):
        alpha_col = d_Alpha32_row.t()
        for r0 in range(0, M_rows, T_tile):
            rem = min(T_tile, M_rows - r0)
            ext.launch_unpack_u32_to_i8(d_W_packed[r0 : r0 + rem].data_ptr(), d_scratch_i8.data_ptr(), rem * 8, None)
            d_Wp_out32[r0 : r0 + rem] = torch._int_mm(d_scratch_i8[:rem], alpha_col)

    # The pruned cone keeps 864 of the 976 cone words of each tall instance. The GPU
    # gather below must equal the NumPy reference prune.
    d_keep_words = torch.tensor(SHA256_PRUNED_KEEP_WORDS, dtype=torch.int64, device="cuda")

    def prune_sha256_tall_gpu(d_V31, S, d_V27_out):
        torch.index_select(d_V31.view(S, 976, 32 * 8), 1, d_keep_words, out=d_V27_out.view(S, 864, 32 * 8))

    # Bit-exact verification of unpack + cublasLt on 2 tall pruned SHA-256 instances (m = N = 27,648).
    S_ver = 2
    d_st = torch.randint(-2**31, 2**31 - 1, (S_ver * 8, 8, 32), dtype=torch.int32, device="cuda")
    d_bl = torch.randint(-2**31, 2**31 - 1, (S_ver * 8, 16, 32), dtype=torch.int32, device="cuda")
    d_Wv = torch.empty((S_ver * 27648, 8), dtype=torch.int32, device="cuda")
    d_Vv31 = torch.empty((S_ver * 31232, 8), dtype=torch.int32, device="cuda")
    lib.launch_sha256_warp_tall_cone(d_st.data_ptr(), d_bl.data_ptr(), d_Wv.data_ptr(), d_Vv31.data_ptr(), S_ver, None)
    torch.cuda.synchronize()
    Vv27_np = np.concatenate([
        prune_sha256_cone_31232_to_27648(d_Vv31[:31232].cpu().numpy().view(np.uint32)),
        prune_sha256_cone_31232_to_27648(d_Vv31[31232:].cpu().numpy().view(np.uint32)),
    ], axis=0)
    d_Vv27 = torch.empty((S_ver * 27648, 8), dtype=torch.int32, device="cuda")
    prune_sha256_tall_gpu(d_Vv31, S_ver, d_Vv27)
    torch.cuda.synchronize()
    assert np.array_equal(d_Vv27.cpu().numpy().view(np.uint32), Vv27_np), "GPU prune != reference prune"
    d_Wp_ver = torch.empty((S_ver * 27648, 32), dtype=torch.int32, device="cuda")
    yv, gv = pass2_yg_cublas(d_Wv, S_ver * 27648, d_Vv27, S_ver * 27648)
    pass3_fold_cublas(d_Wv, S_ver * 27648, d_Wp_ver)
    torch.cuda.synchronize()

    Alpha18_np = d_Alpha32_row[:18, :].t().cpu().numpy()
    J_ver_np = d_J_blk[:, : S_ver * 27648].cpu().numpy()
    Wp18_np = d_Wp_ver[:, :18].cpu().numpy()
    ok_hyb, msg_hyb = verify_gram_fold_proof(
        None, J_ver_np, yv.cpu().numpy(), gv.cpu().numpy(), Alpha18_np, Wp18_np,
        lambda Wp, cs: np.concatenate([
            eval_L_sha256_pruned27648_z(Wp[:27648], cs),
            eval_L_sha256_pruned27648_z(Wp[27648:], cs),
        ], axis=0),
        S_ver * 27648, 20.0,
    )
    assert ok_hyb, f"cublasLt pruned SHA-256 verification failed: {msg_hyb}"
    print("  [PASS] warp-ballot trace + GPU prune + unpack + cublasLt, pruned SHA-256 (m=N=27,648): Y, G, W' verified over Z")

    # 3. Batch sweep: SHA-256 (pruned N=27,648 and unpruned N=31,232) and BLAKE3 (m=N=18,944).
    S_win = 64  # 16,384 hashes per window
    results = []
    for cname, m0, N0 in [
        ("SHA-256-Pruned27k", 27648, 27648),
        ("SHA-256-31k", 27648, 31232),
        ("BLAKE3", 18944, 18944),
    ]:
        M_w = S_win * m0
        N_w = S_win * N0
        d_in1 = torch.randint(-2**31, 2**31 - 1, (S_win * 8, 8, 32), dtype=torch.int32, device="cuda")
        d_in2 = torch.randint(-2**31, 2**31 - 1, (S_win * 8, 16, 32), dtype=torch.int32, device="cuda")
        d_Ww = torch.empty((M_w, 8), dtype=torch.int32, device="cuda")
        d_Vw_alloc = torch.empty((S_win * (31232 if "SHA" in cname else 18944), 8), dtype=torch.int32, device="cuda")
        pruned = cname == "SHA-256-Pruned27k"
        assert pruned or d_Vw_alloc.shape[0] == N_w
        d_Vw = torch.empty((N_w, 8), dtype=torch.int32, device="cuda") if pruned else d_Vw_alloc
        d_Wpw = torch.empty((M_w, 32), dtype=torch.int32, device="cuda")

        def run_tr():
            if "SHA" in cname:
                lib.launch_sha256_warp_tall_cone(d_in1.data_ptr(), d_in2.data_ptr(), d_Ww.data_ptr(), d_Vw_alloc.data_ptr(), S_win, None)
                if pruned:
                    prune_sha256_tall_gpu(d_Vw_alloc, S_win, d_Vw)
            else:
                lib.launch_blake3_warp_tall_cone(d_in1.data_ptr(), d_in2.data_ptr(), d_Ww.data_ptr(), d_Vw_alloc.data_ptr(), S_win, 0, 11, None)

        # Warmup
        for _ in range(3):
            run_tr()
            _ = pass1_int8_left_gemm(d_Ww, M_w)
            _ = pass2_yg_cublas(d_Ww, M_w, d_Vw, N_w)
            pass3_fold_cublas(d_Ww, M_w, d_Wpw)
        torch.cuda.synchronize()

        # Time individual window phases
        iters = 10
        t0 = time.perf_counter()
        for _ in range(iters):
            run_tr()
        torch.cuda.synchronize()
        dt_tr = (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = pass1_int8_left_gemm(d_Ww, M_w)
        torch.cuda.synchronize()
        dt_p1 = (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = pass2_yg_cublas(d_Ww, M_w, d_Vw, N_w)
        torch.cuda.synchronize()
        dt_p2 = (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            pass3_fold_cublas(d_Ww, M_w, d_Wpw)
        torch.cuda.synchronize()
        dt_p3 = (time.perf_counter() - t0) / iters

        print(f"\n--- Stage-1 kernels ({cname}, m0={m0}, N0={N0}) ---")
        for B in (16384, 65536, 262144, 1048576):
            nw = B // 16384
            # Run the trace and the three GEMM passes for nw windows, then the sumcheck fold kernel.
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(nw):
                run_tr()
                _ = pass1_int8_left_gemm(d_Ww, M_w)
            torch.cuda.synchronize()  # pass boundary (J would be squeezed here; this script hashes nothing)
            for _ in range(nw):
                _ = pass2_yg_cublas(d_Ww, M_w, d_Vw, N_w)
            torch.cuda.synchronize()  # pass boundary (Alpha would be squeezed here)
            for _ in range(nw):
                pass3_fold_cublas(d_Ww, M_w, d_Wpw)
            run_gpu_sumcheck_21()     # random tensors, fixed challenges
            torch.cuda.synchronize()
            dt_kernels = time.perf_counter() - t0

            row = {
                "circuit": cname,
                "B": B,
                "witness_bits_B": (B * m0) / 1e9,
                "cone_wires_B": (B * N0) / 1e9,
                "trace_ms": nw * dt_tr * 1e3,
                "p1_int8_left_gemm_ms": nw * dt_p1 * 1e3,
                "p2_yg_cublas_ms": nw * dt_p2 * 1e3,
                "p3_fold_cublas_ms": nw * dt_p3 * 1e3,
                "sumcheck21_fold_kernel_ms": dt_sc21_gpu_ms,
                "stage1_kernels_wall_ms": dt_kernels * 1e3,
            }
            results.append(row)
            print(
                f"  B={B:9,d} ({row['witness_bits_B']:5.2f}B witness bits) | "
                f"Trace={row['trace_ms']:5.1f}ms | INT8-GEMM(no commitment)={row['p1_int8_left_gemm_ms']:6.1f}ms | "
                f"P2(Y+G)={row['p2_yg_cublas_ms']:6.1f}ms | P3(Fold)={row['p3_fold_cublas_ms']:5.1f}ms | "
                f"SC21 kernel={dt_sc21_gpu_ms:4.2f}ms || stage-1 kernels wall = {row['stage1_kernels_wall_ms']:7.1f} ms"
            )
        del d_in1, d_in2, d_Ww, d_Vw_alloc, d_Vw, d_Wpw

    with open("/content/t4_hybrid_kernels_results.json", "w") as f:
        json.dump({
            "device": torch.cuda.get_device_name(0),
            "scope": "stage-1 kernel microbenchmarks; no commitment, no outer PCS, no proof serialization",
            "sumcheck21_fold_kernel_ms": dt_sc21_gpu_ms,
            "rows": results,
        }, f, indent=2)
    print("\n=== STAGE-1 KERNEL MICROBENCHMARKS COMPLETE ===")


if __name__ == "__main__":
    main()
