#!/usr/bin/env python3
"""
Stage-1 kernel microbenchmarks for cuda_tc_fused.cu: fused shared-memory bit-unpack +
WMMA INT8 GEMMs (Gram, projection, fold), the pseudo-Mersenne 256-point NTT Profile B4
module-SIS commitment at rank B4_RANK, and the warp-ballot trace generators. Each
kernel is cross-checked against an exact integer reference before it is timed.

Also timed: an INT8 left-GEMM A W over Z with an int8 key and no modular reduction.
It has the shape of a pass-1 product but is not a commitment; the commitment timed
here is the NTT one.

Not measured: any outer PCS or proof serialization. The script reports no proof size.
"""

import ctypes
import itertools
import json
import math
import os
import subprocess
import time
import numpy as np
import torch

from local_verify import (
    SHA256_IV,
    BLAKE3_IV,
    words_to_bitslices,
    unpack_bitslices_to_int8,
    bitsliced_sha256_cone,
    bitsliced_blake3_cone,
    eval_L_sha256_z,
    eval_L_blake3_z,
    verify_gram_fold_proof,
)
from ntt_verify import B4_RANK, B4_RANK_K1024, P1, P2, find_primitive_root_512, negacyclic_schoolbook


def bitrev8(x: int) -> int:
    r = 0
    for _ in range(8):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


def build_bitrev_zetas(p: int) -> np.ndarray:
    psi = find_primitive_root_512(p)
    return np.array([pow(psi, bitrev8(m), p) for m in range(256)], dtype=np.uint32)


def compile_and_load():
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    so_path = "/content/libcone_tc.so"
    cmd = [
        "nvcc", "-O3", f"-arch={arch}", "--shared", "-Xcompiler", "-fPIC",
        "/content/cuda_tc_fused.cu", "-o", so_path,
    ]
    print("[nvcc] Compiling:", " ".join(cmd))
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"[nvcc] Compiled in {time.perf_counter() - t0:.2f}s")

    lib = ctypes.CDLL(so_path)
    lib.launch_fused_wmma_gram.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.launch_fused_wmma_left_mm.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_fused_wmma_fold.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_fast_pm31_ntt_commit.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    lib.launch_fast_pm31_ntt_commit.restype = ctypes.c_int
    lib.launch_sha256_warp_tall_cone.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.launch_blake3_warp_tall_cone.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    return lib, arch


def ntt_commit(lib, d_W, d_zetas, d_A_hat, d_C_hat, num_polys, T_polys, p, c_pm):
    """A_hat is [kappa, T_polys, 256] and C_hat is [kappa, 256, 256]; kappa is read off A_hat."""
    kappa = d_A_hat.shape[0]
    assert d_A_hat.shape == (kappa, T_polys, 256) and d_C_hat.shape == (kappa, 256, 256)
    rc = lib.launch_fast_pm31_ntt_commit(
        d_W.data_ptr(), d_zetas.data_ptr(), d_A_hat.data_ptr(), d_C_hat.data_ptr(),
        kappa, num_polys, T_polys, p, c_pm, None)
    if rc != 0:
        raise ValueError(f"unsupported module rank {kappa}")


def verify_all_cuda_kernels(lib):
    print("\n=== [1] BIT-FOR-BIT VERIFICATION OF ALL 6 FUSED CUDA C++ TENSOR-CORE & NTT KERNELS ===")
    rng = np.random.default_rng(20261229)

    # 1a. Verify Warp-Ballot SHA-256 & BLAKE3 Tall Positive-Cone Generators against NumPy reference!
    S_test = 2  # 2 * 256 = 512 instances
    states = rng.integers(0, 2**32, size=(S_test * 8, 8, 32), dtype=np.uint32)
    blocks = rng.integers(0, 2**32, size=(S_test * 8, 16, 32), dtype=np.uint32)
    states[0, :, 0] = SHA256_IV
    blocks[0, :, 0] = 0
    blocks[0, 0, 0] = np.uint32(0x61626380)
    blocks[0, 15, 0] = np.uint32(24)

    d_st = torch.from_numpy(states.view(np.int32)).cuda()
    d_bl = torch.from_numpy(blocks.view(np.int32)).cuda()
    d_W_sha = torch.empty((S_test * 27648, 8), dtype=torch.int32, device="cuda")
    d_V_sha = torch.empty((S_test * 31232, 8), dtype=torch.int32, device="cuda")
    lib.launch_sha256_warp_tall_cone(d_st.data_ptr(), d_bl.data_ptr(), d_W_sha.data_ptr(), d_V_sha.data_ptr(), S_test, None)
    torch.cuda.synchronize()

    # Check s_idx = 0 (first 256 instances) against bitsliced_sha256_cone!
    st_s0 = np.transpose(states[:8], (1, 0, 2))  # [8, 8_groups, 32]
    bl_s0 = np.transpose(blocks[:8], (1, 0, 2))  # [16, 8_groups, 32]
    W_ref, V_ref, _ = bitsliced_sha256_cone(words_to_bitslices(st_s0), words_to_bitslices(bl_s0))
    W_got = d_W_sha[:27648].cpu().numpy().view(np.uint32)
    V_got = d_V_sha[:31232].cpu().numpy().view(np.uint32)
    assert np.array_equal(W_got, W_ref), "CUDA Warp-Ballot SHA-256 W_packed mismatch!"
    assert np.array_equal(V_got, V_ref), "CUDA Warp-Ballot SHA-256 V_packed mismatch!"
    print("  [PASS] CUDA Warp-Ballot SHA-256 Positive-Cone Generator matches reference 100% bit-for-bit (all 27,648 W & 31,232 V bit-planes)!")

    # BLAKE3 check
    cvs = rng.integers(0, 2**32, size=(S_test * 8, 8, 32), dtype=np.uint32)
    b3b = rng.integers(0, 2**32, size=(S_test * 8, 16, 32), dtype=np.uint32)
    cvs[0, :, 0] = BLAKE3_IV
    b3b[0, :, 0] = 0
    d_cv = torch.from_numpy(cvs.view(np.int32)).cuda()
    d_b3 = torch.from_numpy(b3b.view(np.int32)).cuda()
    d_W_b3 = torch.empty((S_test * 18944, 8), dtype=torch.int32, device="cuda")
    d_V_b3 = torch.empty((S_test * 18944, 8), dtype=torch.int32, device="cuda")
    lib.launch_blake3_warp_tall_cone(d_cv.data_ptr(), d_b3.data_ptr(), d_W_b3.data_ptr(), d_V_b3.data_ptr(), S_test, 0, 11, None)
    torch.cuda.synchronize()
    Wb3_ref, Vb3_ref, _ = bitsliced_blake3_cone(
        words_to_bitslices(np.transpose(cvs[:8], (1, 0, 2))),
        words_to_bitslices(np.transpose(b3b[:8], (1, 0, 2))),
        counter=0, block_len=0, flags=11,
    )
    assert np.array_equal(d_W_b3[:18944].cpu().numpy().view(np.uint32), Wb3_ref), "CUDA BLAKE3 W mismatch!"
    assert np.array_equal(d_V_b3[:18944].cpu().numpy().view(np.uint32), Vb3_ref), "CUDA BLAKE3 V mismatch!"
    print("  [PASS] CUDA Warp-Ballot BLAKE3 Positive-Cone Generator matches reference 100% bit-for-bit (all 18,944 W & 18,944 V bit-planes)!")

    # 1b. Verify fused WMMA Gram, left-GEMM (projection) and fold on real SHA-256 cone tensors.
    M_t = 27648 * 2  # 55,296 (divisible by 64: 55296 / 64 = 864!)
    N_t = 31232 * 2  # 62,464 (divisible by 64: 62464 / 64 = 976!)
    d_G = torch.zeros((256, 256), dtype=torch.int64, device="cuda")
    lib.launch_fused_wmma_gram(d_V_sha.data_ptr(), d_G.data_ptr(), N_t, None)
    torch.cuda.synchronize()

    V_unp = unpack_bitslices_to_int8(d_V_sha.cpu().numpy().view(np.uint32))  # [62464, 256]
    G_ref = V_unp.astype(np.int64).T @ V_unp.astype(np.int64)
    assert np.array_equal(d_G.cpu().numpy(), G_ref), "CUDA Fused WMMA Gram != exact V^T V!"
    assert np.array_equal(np.diag(d_G.cpu().numpy()), np.sum(V_unp, axis=0)), "diag(G) != sum_rows(V)!"
    print("  [PASS] CUDA Fused Shared-Memory WMMA INT8 Tensor-Core Gram G = V^T V is 100% bit-exact!")

    # Verify Left-MM (P_rows = 256, T_tile = 55296) and Fold (tau = 18) + End-to-End Exact-Z Verifier!
    W_unp = unpack_bitslices_to_int8(d_W_sha.cpu().numpy().view(np.uint32))
    J_np = rng.integers(-1, 2, size=(256, M_t), dtype=np.int8)
    d_J = torch.from_numpy(J_np).cuda()
    d_Y = torch.zeros((256, 256), dtype=torch.int64, device="cuda")
    lib.launch_fused_wmma_left_mm(d_J.data_ptr(), d_W_sha.data_ptr(), d_Y.data_ptr(), 256, M_t, M_t, None)

    Alpha_18 = rng.integers(-127, 128, size=(256, 18), dtype=np.int8)
    Alpha_32 = np.zeros((256, 32), dtype=np.int8)
    Alpha_32[:, :18] = Alpha_18
    d_Alpha = torch.from_numpy(Alpha_32).cuda()
    d_Wp = torch.empty((M_t, 18), dtype=torch.int32, device="cuda")
    lib.launch_fused_wmma_fold(d_W_sha.data_ptr(), d_Alpha.data_ptr(), d_Wp.data_ptr(), M_t, None)
    torch.cuda.synchronize()

    Y_ref = J_np.astype(np.int64) @ W_unp.astype(np.int64)
    Wp_ref = W_unp.astype(np.int32) @ Alpha_18.astype(np.int32)
    assert np.array_equal(d_Y.cpu().numpy(), Y_ref), "CUDA Fused WMMA Left-MM mismatch!"
    assert np.array_equal(d_Wp.cpu().numpy(), Wp_ref), "CUDA Fused WMMA Fold mismatch!"

    def eval_tall_sha2(Wp_tall, cs):
        return np.concatenate([eval_L_sha256_z(Wp_tall[:27648], cs), eval_L_sha256_z(Wp_tall[27648:], cs)], axis=0)

    ok, msg = verify_gram_fold_proof(
        None, J_np, d_Y.cpu().numpy(), d_G.cpu().numpy(), Alpha_18, d_Wp.cpu().numpy(), eval_tall_sha2, M_t, 20.0
    )
    assert ok, f"End-to-end CUDA WMMA proof failed exact-Z verifier: {msg}"
    print("  [PASS] CUDA Fused WMMA Left-MM + Fold + End-to-End Exact-Z Verifier PASSED 100% bit-exact!")

    # 1c. Verify the pseudo-Mersenne 8-stage 256-pt negacyclic NTT commitment against O(d^2)
    #     schoolbook, at both Profile B4 ranks (7 for K = 256, 8 for K = 1024).
    for kappa, (p, c_pm) in itertools.product((B4_RANK, B4_RANK_K1024), ((P1, 511), (P2, 5631))):
        zetas = build_bitrev_zetas(p)
        d_zetas = torch.from_numpy(zetas.view(np.int32)).cuda()
        # 4 polynomials x 256 cols; check column 0 against schoolbook multiplication in Z_p[Y]/(Y^256 + 1).
        w_bits = rng.integers(0, 2**32, size=(4 * 256, 8), dtype=np.uint32)
        d_wb = torch.from_numpy(w_bits.view(np.int32)).cuda()
        # A_hat = NTT(a) with the same butterfly as the kernel, so C_hat = sum_t NTT(a_t) * NTT(w_t)
        # and INTT(C_hat) must equal sum_t negacyclic_schoolbook(a_t, w_t, p).
        a_polys = rng.integers(0, p, size=(kappa, 4, 256), dtype=np.uint32)  # [kappa, T_polys=4, 256]
        def py_ct_ntt(poly256):
            arr = poly256.astype(np.int64).copy()
            k_i = 1
            for length in (128, 64, 32, 16, 8, 4, 2, 1):
                for start in range(0, 256, 2 * length):
                    z = int(zetas[k_i])
                    k_i += 1
                    for j in range(start, start + length):
                        t = (arr[j + length] * z) % p
                        u = arr[j]
                        arr[j] = (u + t) % p
                        arr[j + length] = (u - t) % p
            return arr.astype(np.uint32)

        def py_gs_intt(hat256):
            arr = hat256.astype(np.int64).copy()
            for length in (1, 2, 4, 8, 16, 32, 64, 128):
                k_base = 128 // length
                for idx_g, start in enumerate(range(0, 256, 2 * length)):
                    z_inv = pow(int(zetas[k_base + idx_g]), p - 2, p)
                    for j in range(start, start + length):
                        u = arr[j]
                        v = arr[j + length]
                        arr[j] = (u + v) % p
                        arr[j + length] = ((u - v) * z_inv) % p
            inv256 = pow(256, p - 2, p)
            return ((arr * inv256) % p).astype(np.int64)

        a_hats = np.zeros_like(a_polys)
        for k_row in range(kappa):
            for tp in range(4):
                a_hats[k_row, tp] = py_ct_ntt(a_polys[k_row, tp])
        d_ahat = torch.from_numpy(a_hats.view(np.int32)).cuda()
        d_chat = torch.zeros((kappa, 256, 256), dtype=torch.int64, device="cuda")
        ntt_commit(lib, d_wb, d_zetas, d_ahat, d_chat, 4, 4, p, c_pm)
        torch.cuda.synchronize()

        chat_col0 = (d_chat.cpu().numpy()[:, :, 0] % p).astype(np.uint32)  # [kappa, 256]
        w_col0 = ((w_bits[:, 0] >> np.uint32(0)) & np.uint32(1)).reshape(4, 256)
        for k_row in range(kappa):
            got_poly = py_gs_intt(chat_col0[k_row])
            ref_poly = np.zeros(256, dtype=np.int64)
            for tp in range(4):
                ref_poly = (ref_poly + negacyclic_schoolbook(a_polys[k_row, tp], w_col0[tp], p)) % p
            assert np.array_equal(got_poly, ref_poly), f"CUDA PM31 NTT commit mismatch mod {p} at rank {kappa}, row {k_row}"
        print(f"  [PASS] CUDA pseudo-Mersenne (2^31 == {c_pm} mod {p}) 256-pt NTT commit, rank {kappa}, matches O(d^2) schoolbook")
    bad = torch.zeros((4, 4, 256), dtype=torch.int32, device="cuda")
    assert lib.launch_fast_pm31_ntt_commit(
        d_wb.data_ptr(), d_zetas.data_ptr(), bad.data_ptr(), bad.data_ptr(), 4, 4, 4, P1, 511, None) == -1


def run_fused_benchmarks(lib, arch):
    print(f"\n=== [2] FUSED SHARED-MEMORY WMMA INT8 & PM31-NTT STAGE-1 KERNEL MICROBENCHMARKS ({torch.cuda.get_device_name(0)}, {arch}) ===")

    # 2a. Fused shared-memory WMMA Gram [256, 2^20] x [2^20, 256].
    N_1m = 1048576
    d_Vp = torch.randint(-2**31, 2**31 - 1, (N_1m, 8), dtype=torch.int32, device="cuda")
    d_G = torch.zeros((256, 256), dtype=torch.int64, device="cuda")
    for _ in range(5):
        lib.launch_fused_wmma_gram(d_Vp.data_ptr(), d_G.data_ptr(), N_1m, None)
    torch.cuda.synchronize()
    iters = 30
    t0 = time.perf_counter()
    for _ in range(iters):
        lib.launch_fused_wmma_gram(d_Vp.data_ptr(), d_G.data_ptr(), N_1m, None)
    torch.cuda.synchronize()
    dt_gram = (time.perf_counter() - t0) / iters
    gram_tops = (2.0 * 256 * 256 * N_1m / dt_gram) / 1e12
    print(f"  Fused SMEM WMMA Gram [256, 2^20]x[2^20, 256]: {dt_gram*1e3:.3f} ms | {gram_tops:.2f} INT8 TOPS")

    # 2b. Pass-1 kernels on M = 2^18 x K = 256 (67.1M witness bits): the Profile B4 NTT
    #     commitment at rank B4_RANK, and an unreduced INT8 left-GEMM of the same shape
    #     that is not a commitment (int8 key, no modulus).
    M_test = 262144
    d_Wp_test = d_Vp[:M_test]
    d_A_gemm = torch.randint(-127, 127, (1536, 16384), dtype=torch.int8, device="cuda")
    d_C_gemm = torch.zeros((1536, 256), dtype=torch.int64, device="cuda")
    for _ in range(5):
        lib.launch_fused_wmma_left_mm(d_A_gemm.data_ptr(), d_Wp_test.data_ptr(), d_C_gemm.data_ptr(), 1536, 16384, M_test, None)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        lib.launch_fused_wmma_left_mm(d_A_gemm.data_ptr(), d_Wp_test.data_ptr(), d_C_gemm.data_ptr(), 1536, 16384, M_test, None)
    torch.cuda.synchronize()
    dt_gemm = (time.perf_counter() - t0) / 20
    gemm_tops = (2.0 * 1536 * M_test * 256 / dt_gemm) / 1e12

    d_z1 = torch.from_numpy(build_bitrev_zetas(P1).view(np.int32)).cuda()
    d_z2 = torch.from_numpy(build_bitrev_zetas(P2).view(np.int32)).cuda()
    d_Ah1 = torch.randint(0, P1, (B4_RANK, 64, 256), dtype=torch.int32, device="cuda")
    d_Ah2 = torch.randint(0, P2, (B4_RANK, 64, 256), dtype=torch.int32, device="cuda")
    d_Ch1 = torch.zeros((B4_RANK, 256, 256), dtype=torch.int64, device="cuda")
    d_Ch2 = torch.zeros((B4_RANK, 256, 256), dtype=torch.int64, device="cuda")
    num_polys = M_test // 256  # 1024

    def ntt_commit_both(d_W, n_polys):
        ntt_commit(lib, d_W, d_z1, d_Ah1, d_Ch1, n_polys, 64, P1, 511)
        ntt_commit(lib, d_W, d_z2, d_Ah2, d_Ch2, n_polys, 64, P2, 5631)

    for _ in range(5):
        ntt_commit_both(d_Wp_test, num_polys)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        ntt_commit_both(d_Wp_test, num_polys)
    torch.cuda.synchronize()
    dt_ntt = (time.perf_counter() - t0) / 20
    print(f"  Pass-1 kernels, M=2^18 x K=256 (67.1M bits):")
    print(f"    Profile B4 PM31 256-pt NTT commitment, 2x31b RNS, rank {B4_RANK}: {dt_ntt*1e3:.3f} ms ({(M_test*256/dt_ntt)/1e9:.2f} Gbit/s)")
    print(f"    Unreduced INT8 left-GEMM, 1536 rows (not a commitment): {dt_gemm*1e3:.3f} ms ({(M_test*256/dt_gemm)/1e9:.2f} Gbit/s | {gemm_tops:.2f} TOPS)")
    del d_Vp, d_C_gemm

    # 2c. The three stage-1 passes across B = 2^14, 2^16, 2^18, 2^20, with K = 256 tall
    # columns and M = (B / 256) * m0:
    #   pass 1 streams tiles into the NTT commitment C_hat [B4_RANK, 256, 256] per prime,
    #   pass 2 streams tiles into Y [256, 256] and G [256, 256],
    #   pass 3 streams tiles into W' [M, 18].
    # Nothing is hashed between passes and no outer PCS runs after pass 3, so these are
    # kernel wall times, not prover times. The unreduced INT8 left-GEMM is timed beside
    # the NTT commitment as a GEMM-throughput reference only.
    # The 2-stage figures keep M fixed at S=64 and fold n_chunks*18 16-bit columns as
    # 2 INT8 limbs = ceil(36*n_chunks / 256) further blocks.
    S_win = 64  # 64 * 256 = 16,384 hashes per GDDR6 streaming tile window (< 180 MB VRAM!)
    d_J_blk = torch.randint(-1, 2, (256, 16384), dtype=torch.int8, device="cuda")
    d_Y_out = torch.zeros((256, 256), dtype=torch.int64, device="cuda")
    d_C_out = torch.zeros((1536, 256), dtype=torch.int64, device="cuda")
    d_Alpha32 = torch.randint(-127, 128, (256, 32), dtype=torch.int8, device="cuda")

    rows_out = []
    for cname, m0, N0 in [("SHA-256", 27648, 31232), ("BLAKE3", 18944, 18944)]:
        M_win = S_win * m0
        N_win = S_win * N0
        d_in1 = torch.randint(-2**31, 2**31 - 1, (S_win * 8, 8, 32), dtype=torch.int32, device="cuda")
        d_in2 = torch.randint(-2**31, 2**31 - 1, (S_win * 8, 16, 32), dtype=torch.int32, device="cuda")
        d_W_win = torch.empty((M_win, 8), dtype=torch.int32, device="cuda")
        d_V_win = torch.empty((N_win, 8), dtype=torch.int32, device="cuda")
        d_Wp_win = torch.empty((M_win, 18), dtype=torch.int32, device="cuda")

        def run_trace():
            if cname == "SHA-256":
                lib.launch_sha256_warp_tall_cone(d_in1.data_ptr(), d_in2.data_ptr(), d_W_win.data_ptr(), d_V_win.data_ptr(), S_win, None)
            else:
                lib.launch_blake3_warp_tall_cone(d_in1.data_ptr(), d_in2.data_ptr(), d_W_win.data_ptr(), d_V_win.data_ptr(), S_win, 0, 11, None)

        for _ in range(5):
            run_trace()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            run_trace()
        torch.cuda.synchronize()
        dt_tr_win = (time.perf_counter() - t0) / 20

        # Pass 1 on M_win: unreduced INT8 left-GEMM reference, then the NTT commitment.
        for _ in range(5):
            lib.launch_fused_wmma_left_mm(d_A_gemm.data_ptr(), d_W_win.data_ptr(), d_C_out.data_ptr(), 1536, 16384, M_win, None)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            lib.launch_fused_wmma_left_mm(d_A_gemm.data_ptr(), d_W_win.data_ptr(), d_C_out.data_ptr(), 1536, 16384, M_win, None)
        torch.cuda.synchronize()
        dt_p1_gemm_win = (time.perf_counter() - t0) / 20

        np_win = M_win // 256
        for _ in range(5):
            ntt_commit_both(d_W_win, np_win)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            ntt_commit_both(d_W_win, np_win)
        torch.cuda.synchronize()
        dt_p1_ntt_win = (time.perf_counter() - t0) / 15

        # Pass 2: Projection Y = J W + Gram G = V^T V
        for _ in range(5):
            lib.launch_fused_wmma_left_mm(d_J_blk.data_ptr(), d_W_win.data_ptr(), d_Y_out.data_ptr(), 256, 16384, M_win, None)
            lib.launch_fused_wmma_gram(d_V_win.data_ptr(), d_G.data_ptr(), N_win, None)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            lib.launch_fused_wmma_left_mm(d_J_blk.data_ptr(), d_W_win.data_ptr(), d_Y_out.data_ptr(), 256, 16384, M_win, None)
            lib.launch_fused_wmma_gram(d_V_win.data_ptr(), d_G.data_ptr(), N_win, None)
        torch.cuda.synchronize()
        dt_p2_win = (time.perf_counter() - t0) / 20

        # Pass 3: Fold W' = W @ Alpha
        for _ in range(5):
            lib.launch_fused_wmma_fold(d_W_win.data_ptr(), d_Alpha32.data_ptr(), d_Wp_win.data_ptr(), M_win, None)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            lib.launch_fused_wmma_fold(d_W_win.data_ptr(), d_Alpha32.data_ptr(), d_Wp_win.data_ptr(), M_win, None)
        torch.cuda.synchronize()
        dt_p3_win = (time.perf_counter() - t0) / 20

        print(f"\n--- Fused CUDA WMMA stage-1 kernels ({cname}, 16,384-instance streaming window) ---")
        for B in (16384, 65536, 262144, 1048576):
            n_w = B // 16384
            # Run all n_w windows on the GPU, first with the INT8 left-GEMM reference as pass 1.
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            # Pass 1 stream (and trace gen):
            for _ in range(n_w):
                run_trace()
                lib.launch_fused_wmma_left_mm(d_A_gemm.data_ptr(), d_W_win.data_ptr(), d_C_out.data_ptr(), 1536, 16384, M_win, None)
            torch.cuda.synchronize()  # pass boundary (J would be squeezed here; this script hashes nothing)
            # Pass 2 stream:
            for _ in range(n_w):
                lib.launch_fused_wmma_left_mm(d_J_blk.data_ptr(), d_W_win.data_ptr(), d_Y_out.data_ptr(), 256, 16384, M_win, None)
                lib.launch_fused_wmma_gram(d_V_win.data_ptr(), d_G.data_ptr(), N_win, None)
            torch.cuda.synchronize()  # pass boundary (Alpha would be squeezed here)
            # Pass 3 stream:
            for _ in range(n_w):
                lib.launch_fused_wmma_fold(d_W_win.data_ptr(), d_Alpha32.data_ptr(), d_Wp_win.data_ptr(), M_win, None)
            torch.cuda.synchronize()
            dt_live_1stage_gemm = time.perf_counter() - t0

            # The same three passes with the Profile B4 NTT commitment as pass 1.
            t0 = time.perf_counter()
            for _ in range(n_w):
                run_trace()
                ntt_commit_both(d_W_win, np_win)
            torch.cuda.synchronize()
            for _ in range(n_w):
                lib.launch_fused_wmma_left_mm(d_J_blk.data_ptr(), d_W_win.data_ptr(), d_Y_out.data_ptr(), 256, 16384, M_win, None)
                lib.launch_fused_wmma_gram(d_V_win.data_ptr(), d_G.data_ptr(), N_win, None)
            torch.cuda.synchronize()
            for _ in range(n_w):
                lib.launch_fused_wmma_fold(d_W_win.data_ptr(), d_Alpha32.data_ptr(), d_Wp_win.data_ptr(), M_win, None)
            torch.cuda.synchronize()
            dt_live_1stage_ntt = time.perf_counter() - t0

            # Optional 2-Stage 2-Limb INT8 cost (if keeping M fixed at 1.77M/1.21M instead of tall M):
            st2_2limb_blocks = 0 if n_w == 1 else int(math.ceil((36 * n_w) / 256.0))
            dt_st2_2limb_gemm = st2_2limb_blocks * (dt_p1_gemm_win + dt_p2_win + dt_p3_win)
            dt_st2_2limb_ntt = st2_2limb_blocks * (dt_p1_ntt_win + dt_p2_win + dt_p3_win)

            r = {
                "circuit": cname,
                "B": B,
                "ntt_b4_rank": B4_RANK,
                "witness_bits_B": (B * m0) / 1e9,
                "cone_wires_B": (B * N0) / 1e9,
                "trace_ms": n_w * dt_tr_win * 1e3,
                "p1_pm31_ntt_ms": n_w * dt_p1_ntt_win * 1e3,
                "p1_int8_left_gemm_ms": n_w * dt_p1_gemm_win * 1e3,
                "p2_proj_gram_ms": n_w * dt_p2_win * 1e3,
                "p3_fold_ms": n_w * dt_p3_win * 1e3,
                "stage1_kernels_ntt_ms": dt_live_1stage_ntt * 1e3,
                "stage1_kernels_ntt_khps": (B / dt_live_1stage_ntt) / 1e3,
                "two_stage_2limb_kernels_ntt_khps": (B / (dt_live_1stage_ntt + dt_st2_2limb_ntt)) / 1e3,
                "gemm_only_3pass_ms": dt_live_1stage_gemm * 1e3,
                "gemm_only_3pass_khps": (B / dt_live_1stage_gemm) / 1e3,
                "gemm_only_two_stage_2limb_khps": (B / (dt_live_1stage_gemm + dt_st2_2limb_gemm)) / 1e3,
            }
            rows_out.append(r)
            print(
                f"  B={B:9,d} ({r['witness_bits_B']:5.2f}B witness bits) | "
                f"Trace={r['trace_ms']:6.1f}ms | P1(PM31-NTT rank {B4_RANK})={r['p1_pm31_ntt_ms']:6.1f}ms | "
                f"P2(Y+G)={r['p2_proj_gram_ms']:6.1f}ms | P3(Fold)={r['p3_fold_ms']:5.1f}ms || "
                f"stage-1 kernels: {r['stage1_kernels_ntt_khps']:6.1f} kH/s ({r['stage1_kernels_ntt_ms']:.1f}ms), "
                f"2-stage(2-limb): {r['two_stage_2limb_kernels_ntt_khps']:6.1f} kH/s || "
                f"no-commitment GEMM reference: P1={r['p1_int8_left_gemm_ms']:6.1f}ms, "
                f"3 passes {r['gemm_only_3pass_khps']:6.1f} kH/s"
            )
        del d_in1, d_in2, d_W_win, d_V_win, d_Wp_win

    out = {
        "device": torch.cuda.get_device_name(0),
        "arch": arch,
        "scope": "stage-1 kernel microbenchmarks; no transcript hashing, no outer PCS, no proof serialization",
        "ntt_b4_rank": B4_RANK,
        "gram_1M_ms": dt_gram * 1e3,
        "gram_1M_tops": gram_tops,
        "commit_67M_pm31_ntt_ms": dt_ntt * 1e3,
        "int8_left_gemm_67M_ms": dt_gemm * 1e3,
        "int8_left_gemm_67M_tops": gemm_tops,
        "batches": rows_out,
    }
    with open("/content/t4_cuda_tc_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\n=== FUSED CUDA STAGE-1 KERNEL MICROBENCHMARKS COMPLETE ===")


if __name__ == "__main__":
    lib, arch = compile_and_load()
    verify_all_cuda_kernels(lib)
    run_fused_benchmarks(lib, arch)
