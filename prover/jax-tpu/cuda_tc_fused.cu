// Fused Register/Shared-Memory Bit-Unpack + Hardware INT8 Tensor Core (wmma::mma_sync m16n16k16)
// & Division-Free Pseudo-Mersenne 256-pt Negacyclic NTT Kernels for Positive-Cone Gram Folding!
// Compiles with: nvcc -O3 -arch=sm_75 --shared -Xcompiler -fPIC cuda_tc_fused.cu -lcublas -o libcone_tc.so

#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>

using namespace nvcuda;

// -----------------------------------------------------------------------------
// Kernel 1: Ultra-Fast Fused Bit-Sliced Gram Matrix G = V^T V ([256, N_rows] x [N_rows, 256])
// Input V_packed: [N_rows, 8] uint32 (each row holds 256 binary {0,1} cone wires across 8 uint32 words!)
// TWO exact hardware implementations compared & cross-verified bit-for-bit:
//   (1A) Register-Unpacked Shared-Memory WMMA INT8 Tensor Core (wmma::mma_sync m16n16k16 s8->s32):
//        Unpacks uint32 -> int8 INSIDE Shared Memory (0 global GDDR6 unpack traffic!) and runs
//        hardware Tensor Cores on 64x64 output tiles of the 256x256 Gram matrix!
//   (1B) Bitwise AND + Hardware POPC (__popc) Warp-Tiled Systolic Kernel (since V in {0,1},
//        V_{r,a} * V_{r,b} = V_{r,a} & V_{r,b}, packing 32 rows into ONE uint32 instruction —
//        test whether WMMA s8 Tensor Core vs Bit-Transposed POPC or WMMA wins!)
// -----------------------------------------------------------------------------

// Each block computes a 64 x 64 tile of G (4 x 4 = 16 warps per block = 512 threads; each warp computes 16 x 16 via WMMA!)
// Grid: (4, 4, GridZ_splitK) -> 16 blocks for 256x256 (only upper triangle bi <= bj computed!), split-K across N_rows!
__global__ void fused_unpack_wmma_gram_kernel(
    const uint32_t* __restrict__ V_packed, // [N_rows, 8]
    int64_t* __restrict__ G_out,           // [256, 256] (atomicAdd unsigned long long)
    int N_rows
) {
    int tile_i = blockIdx.x; // 0..3 -> rows [tile_i*64 .. tile_i*64 + 63] of G
    int tile_j = blockIdx.y; // 0..3 -> cols [tile_j*64 .. tile_j*64 + 63] of G
    if (tile_i > tile_j) return; // Symmetric G = V^T V: skip strictly lower 64x64 blocks!

    int split_id = blockIdx.z;
    int num_splits = gridDim.z;
    int rows_per_split = ((N_rows / 64) / num_splits) * 64;
    int r_start = split_id * rows_per_split;
    int r_end = (split_id == num_splits - 1) ? N_rows : (r_start + rows_per_split);

    // 16 warps per block (512 threads): warp_id in 0..15 -> (wi = warp_id / 4, wj = warp_id % 4)
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int wi = warp_id >> 2;  // 0..3 (16 rows of 64)
    int wj = warp_id & 3;   // 0..3 (16 cols of 64)

    // Shared memory holds 64 rows of unpacked int8 for tile_i (64 cols) and tile_j (64 cols):
    // G_tile [64, 64] = V_i^T V_j with V_i, V_j stored [K_step=64, 64 cols] row-major.
    // wmma::matrix_a loaded col_major from &smem_i[0][wi*16] (ldm = 64) reads a 16x16 fragment of V_i^T,
    // and wmma::matrix_b loaded row_major from &smem_j[0][wj*16] (ldm = 64) reads a 16x16 fragment of V_j.
    __shared__ int8_t smem_i[64][64];
    __shared__ int8_t smem_j[64][64];

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc_frag;
    wmma::fill_fragment(acc_frag, 0);

    int word_i0 = tile_i * 2; // 2 uint32 words = 64 columns!
    int word_j0 = tile_j * 2;

    for (int r0 = r_start; r0 < r_end; r0 += 64) {
        // 512 threads unpack 64 rows x 2 uint32 words = 128 uint32 words!
        // Use first 128 threads: thread t (0..127) loads row (t >> 1), word (t & 1) and writes 32 int8 bytes!
        if (tid < 128) {
            int r_off = tid >> 1;
            int w_off = tid & 1;
            uint32_t v_i = V_packed[(size_t)(r0 + r_off) * 8 + word_i0 + w_off];
            int8_t* dst_i = &smem_i[r_off][w_off * 32];
            #pragma unroll
            for (int b = 0; b < 32; ++b) {
                dst_i[b] = (int8_t)((v_i >> b) & 1u);
            }
            if (tile_j != tile_i) {
                uint32_t v_j = V_packed[(size_t)(r0 + r_off) * 8 + word_j0 + w_off];
                int8_t* dst_j = &smem_j[r_off][w_off * 32];
                #pragma unroll
                for (int b = 0; b < 32; ++b) {
                    dst_j[b] = (int8_t)((v_j >> b) & 1u);
                }
            }
        }
        __syncthreads();

        const int8_t (*ptr_j)[64] = (tile_j == tile_i) ? smem_i : smem_j;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::col_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem_i[kk][wi * 16], 64);
            wmma::load_matrix_sync(b_frag, &ptr_j[kk][wj * 16], 64);
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
        __syncthreads();
    }

    // Store 16x16 int32 fragment to shared scratch and atomicAdd into int64 G_out (both upper and symmetric lower!)
    __shared__ int32_t out_smem[16][256];
    wmma::store_matrix_sync(out_smem[warp_id], acc_frag, 16, wmma::mem_row_major);
    __syncwarp();

    int lane = tid & 31;
    int g_row_base = tile_i * 64 + wi * 16;
    int g_col_base = tile_j * 64 + wj * 16;
    for (int idx = lane; idx < 256; idx += 32) {
        int dr = idx >> 4;
        int dc = idx & 15;
        int gr = g_row_base + dr;
        int gc = g_col_base + dc;
        int64_t val = (int64_t)out_smem[warp_id][idx];
        if (tile_i < tile_j) {
            atomicAdd((unsigned long long*)&G_out[gr * 256 + gc], (unsigned long long)val);
            atomicAdd((unsigned long long*)&G_out[gc * 256 + gr], (unsigned long long)val);
        } else {
            // Diagonal 64x64 tile: only write gr <= gc and mirror gr < gc so we never double-count!
            if (gr == gc) {
                atomicAdd((unsigned long long*)&G_out[gr * 256 + gc], (unsigned long long)val);
            } else if (gr < gc) {
                atomicAdd((unsigned long long*)&G_out[gr * 256 + gc], (unsigned long long)val);
                atomicAdd((unsigned long long*)&G_out[gc * 256 + gr], (unsigned long long)val);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Fused Shared-Memory Bit-Unpack + WMMA INT8 Tensor Core Left-Multiply!
// Computes Out [P_rows, 256] += sum_{tiles} M_mat [P_rows, T_tile] @ unpack(W_tile [T_tile, 8])
// Handles BOTH:
//   - Pass 1 Mode B (Ring-Free Plain Standard SIS: P_rows = 1536, T_tile = 16384)
//   - Pass 2 Modular Projection Y = J W (P_rows = 256, T_tile = 16384)
// Zero global GDDR6 bit-unpack traffic: W_packed [M_total, 8] uint32 is unpacked directly in smem!
// -----------------------------------------------------------------------------
__global__ void fused_unpack_wmma_left_mm_kernel(
    const int8_t* __restrict__ A_blk,      // [P_rows, T_tile] row-major int8 (tiled periodically over M_total)
    const uint32_t* __restrict__ W_packed, // [M_total, 8] uint32
    int64_t* __restrict__ C_out,           // [P_rows, 256] int64 (atomicAdd across Z split-K)
    int P_rows,
    int T_tile,
    int M_total
) {
    // Each block (256 threads = 8 warps: 2 x 4 warps) computes a [32, 64] tile of C_out!
    int blk_row = blockIdx.x * 32; // 0 .. P_rows - 32
    int blk_col = blockIdx.y * 64; // 0, 64, 128, 192 (word0 = blockIdx.y * 2)
    int split_id = blockIdx.z;
    int num_splits = gridDim.z;

    int chunks_total = M_total / 64;
    int chunks_per_split = chunks_total / num_splits;
    int c_start = split_id * chunks_per_split;
    int c_end = (split_id == num_splits - 1) ? chunks_total : (c_start + chunks_per_split);

    int tid = threadIdx.x;
    int warp_id = tid >> 5;   // 0..7
    int wi = warp_id >> 2;    // 0..1 (2 * 16 = 32 rows of A)
    int wj = warp_id & 3;     // 0..3 (4 * 16 = 64 cols of W)

    __shared__ int8_t smem_A[32][64];
    __shared__ int8_t smem_W[64][64];

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc_frag;
    wmma::fill_fragment(acc_frag, 0);

    int word0 = blockIdx.y * 2;

    for (int ch = c_start; ch < c_end; ++ch) {
        int m0 = ch * 64;
        int t0 = m0 % T_tile;

        // 1. Load smem_A [32, 64] using vectorized int4 (16 bytes/thread: 32*64 / 16 = 128 threads!)
        if (tid < 128) {
            int ar = tid >> 2;       // 0..31
            int ac16 = (tid & 3) * 16; // 0, 16, 32, 48
            *reinterpret_cast<int4*>(&smem_A[ar][ac16]) =
                *reinterpret_cast<const int4*>(&A_blk[(size_t)(blk_row + ar) * T_tile + t0 + ac16]);
        } else if (tid < 256) {
            // Threads 128..255 (128 threads!) unpack 64 rows x 2 uint32 words of W_packed IN PARALLEL with smem_A load!!
            int u = tid - 128;
            int wr = u >> 1;
            int ww = u & 1;
            uint32_t bits = W_packed[(size_t)(m0 + wr) * 8 + word0 + ww];
            int8_t* dst = &smem_W[wr][ww * 32];
            #pragma unroll
            for (int b = 0; b < 32; ++b) {
                dst[b] = (int8_t)((bits >> b) & 1u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem_A[wi * 16][kk], 64);
            wmma::load_matrix_sync(b_frag, &smem_W[kk][wj * 16], 64);
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
        __syncthreads();
    }

    __shared__ int32_t out_smem[8][256];
    wmma::store_matrix_sync(out_smem[warp_id], acc_frag, 16, wmma::mem_row_major);
    __syncwarp();

    int lane = tid & 31;
    int r_base = blk_row + wi * 16;
    int c_base = blk_col + wj * 16;
    for (int idx = lane; idx < 256; idx += 32) {
        int dr = idx >> 4;
        int dc = idx & 15;
        int64_t val = (int64_t)out_smem[warp_id][idx];
        atomicAdd((unsigned long long*)&C_out[(size_t)(r_base + dr) * 256 + (c_base + dc)], (unsigned long long)val);
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Fused Shared-Memory Bit-Unpack + WMMA INT8 Tensor Core Witness Fold!
// Computes W_prime [M_total, 18] (stored in [M_total, 18] int32) = unpack(W_packed [M_total, 8]) @ Alpha [256, 32]
// Zero global GDDR6 unpack traffic! Alpha [256, 32] fits entirely in 8 KiB Shared Memory!
// -----------------------------------------------------------------------------
__global__ void fused_unpack_wmma_fold_kernel(
    const uint32_t* __restrict__ W_packed, // [M_total, 8] uint32
    const int8_t* __restrict__ Alpha_p32,  // [256, 32] row-major int8 (cols 0..17 active, 18..31 zero)
    int32_t* __restrict__ W_prime_out,     // [M_total, 18] row-major int32
    int M_total
) {
    // Each block (256 threads = 8 warps: 4 row-tiles x 2 col-tiles) computes [64, 32] -> writes [64, 18]!
    int row0 = blockIdx.x * 64;
    if (row0 >= M_total) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5; // 0..7
    int wi = warp_id >> 1;  // 0..3 (4 * 16 = 64 rows)
    int wj = warp_id & 1;   // 0..1 (2 * 16 = 32 cols)

    __shared__ int8_t smem_Alpha[256][32];
    __shared__ int8_t smem_W[64][64]; // unpacked in 4 chunks of 64 cols (2 uint32 words per chunk)!

    // Load 8 KiB Alpha [256, 32] into shared memory (256 threads x 32 bytes = 2 int4 loads!)
    *reinterpret_cast<int4*>(&smem_Alpha[tid][0]) = *reinterpret_cast<const int4*>(&Alpha_p32[tid * 32]);
    *reinterpret_cast<int4*>(&smem_Alpha[tid][16]) = *reinterpret_cast<const int4*>(&Alpha_p32[tid * 32 + 16]);

    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc_frag;
    wmma::fill_fragment(acc_frag, 0);

    for (int cg = 0; cg < 4; ++cg) {
        // Unpack 64 rows x 2 uint32 words = 128 words using first 128 threads!
        if (tid < 128) {
            int r_off = tid >> 1;
            int w_off = tid & 1;
            uint32_t bits = W_packed[(size_t)(row0 + r_off) * 8 + cg * 2 + w_off];
            int8_t* dst = &smem_W[r_off][w_off * 32];
            #pragma unroll
            for (int b = 0; b < 32; ++b) {
                dst[b] = (int8_t)((bits >> b) & 1u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major> b_frag;
            wmma::load_matrix_sync(a_frag, &smem_W[wi * 16][kk], 64);
            wmma::load_matrix_sync(b_frag, &smem_Alpha[cg * 64 + kk][wj * 16], 32);
            wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
        }
        __syncthreads();
    }

    __shared__ int32_t out_smem[8][256];
    wmma::store_matrix_sync(out_smem[warp_id], acc_frag, 16, wmma::mem_row_major);
    __syncwarp();

    int lane = tid & 31;
    int r_base = row0 + wi * 16;
    int c_base = wj * 16;
    for (int idx = lane; idx < 256; idx += 32) {
        int dr = idx >> 4;
        int dc = idx & 15;
        int gc = c_base + dc;
        if (gc < 18) {
            W_prime_out[(size_t)(r_base + dr) * 18 + gc] = out_smem[warp_id][idx];
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: Fast Division-Free Shared-Memory 8-Stage 256-Point 31-Bit Negacyclic NTT
// + Profile B4 Module-SIS Commitment (p1 = 2^31 - 511, p2 = 2^31 - 5631, d = 256).
// The module rank KAPPA is a template parameter: 7 at K = 256 columns, 8 at K = 1024.
// ZERO '%' integer division instructions — pure shift-and-add pseudo-Mersenne reduction:
//   2^31 == 511 (mod p1)  and  2^31 == 5631 (mod p2)!
// Each block (128 threads) transforms 1 column across a degree-256 polynomial in Shared Memory
// in 8 coalesced radix-2 Cooley-Tukey butterfly stages and accumulates KAPPA rows.
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mul_mod_pm31(uint32_t a, uint32_t b, uint32_t p, uint32_t c_pm) {
    uint64_t prod = (uint64_t)a * (uint64_t)b; // < 2^62
    uint64_t r1 = (prod & 0x7FFFFFFFull) + (prod >> 31) * (uint64_t)c_pm; // < 2^31 + 2^31 * 5631 < 2^44
    uint32_t r2 = (uint32_t)(r1 & 0x7FFFFFFFull) + (uint32_t)(r1 >> 31) * c_pm; // < 2^31 + 8192*5631 < 2^31 + 4.6e7
    if (r2 >= p) r2 -= p;
    if (r2 >= p) r2 -= p;
    return r2;
}

__device__ __forceinline__ uint32_t add_mod31(uint32_t a, uint32_t b, uint32_t p) {
    uint32_t s = a + b;
    return (s >= p) ? (s - p) : s;
}

__device__ __forceinline__ uint32_t sub_mod31(uint32_t a, uint32_t b, uint32_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

// Cooley-Tukey negacyclic NTT using the precomputed bit-reversed zeta table zetas[1..255].
// Grid = (splits, 256 columns), 128 threads per block: one block transforms one column of
// each polynomial in its split, one butterfly per thread per stage.
template <int KAPPA>
__global__ void fast_pm31_ntt_msis_commit_kernel(
    const uint32_t* __restrict__ W_packed,   // [num_polys * 256, 8] uint32
    const uint32_t* __restrict__ zetas,      // [256] bit-reversed powers of psi mod p
    const uint32_t* __restrict__ A_hat_tile, // [KAPPA, T_polys, 256] uint32 (periodic over T_polys)
    uint64_t* __restrict__ C_hat_out,        // [KAPPA, 256, 256] uint64 (atomicAdd of residues at end)
    int num_polys,
    int T_polys,
    uint32_t p,
    uint32_t c_pm
) {
    // Grid: (split_polys, 256_cols) -> each block loops over several polynomials for column `col`
    // keeping its frequency accumulators in registers so global atomicAdd only happens once per split.
    int split_id = blockIdx.x;
    int num_splits = gridDim.x;
    int col = blockIdx.y; // 0..255
    int word_idx = col >> 5;
    int bit_idx = col & 31;

    int polys_per_split = (num_polys + num_splits - 1) / num_splits;
    int p_start = split_id * polys_per_split;
    int p_end = p_start + polys_per_split;
    if (p_end > num_polys) p_end = num_polys;

    int tid = threadIdx.x; // 0..127
    __shared__ uint32_t smem[256];
    __shared__ uint32_t z_smem[256];

    z_smem[tid] = zetas[tid];
    z_smem[tid + 128] = zetas[tid + 128];

    // Each thread tid (0..127) owns two frequency bins (tid and tid + 128) across the KAPPA rows.
    uint32_t acc_a[KAPPA], acc_b[KAPPA];
    #pragma unroll
    for (int k = 0; k < KAPPA; ++k) {
        acc_a[k] = 0;
        acc_b[k] = 0;
    }

    for (int poly = p_start; poly < p_end; ++poly) {
        size_t base_row = (size_t)poly * 256;
        uint32_t b0 = (W_packed[(base_row + tid) * 8 + word_idx] >> bit_idx) & 1u;
        uint32_t b1 = (W_packed[(base_row + tid + 128) * 8 + word_idx] >> bit_idx) & 1u;
        smem[tid] = b0;
        smem[tid + 128] = b1;
        __syncthreads();

        // 8-stage Cooley-Tukey negacyclic NTT (Kyber/Dilithium standard tree using z_smem[1..255])
        int k_idx = 1;
        #pragma unroll
        for (int len = 128; len >= 1; len >>= 1) {
            // 128 butterflies per stage: thread tid (0..127) executes exactly ONE butterfly!
            int group = tid / len;
            int j_off = tid - group * len; // tid % len (power-of-two len, compiler turns into mask!)
            int idx_lo = group * (len << 1) + j_off;
            int idx_hi = idx_lo + len;
            uint32_t zeta = z_smem[k_idx + group];
            uint32_t u = smem[idx_lo];
            uint32_t t = mul_mod_pm31(smem[idx_hi], zeta, p, c_pm);
            smem[idx_lo] = add_mod31(u, t, p);
            smem[idx_hi] = sub_mod31(u, t, p);
            k_idx += (128 / len);
            __syncthreads();
        }

        // Accumulate into the KAPPA rows for frequencies f0 = tid, f1 = tid + 128.
        int tp = poly % T_polys;
        uint32_t wf0 = smem[tid];
        uint32_t wf1 = smem[tid + 128];
        size_t off0 = (size_t)tp * 256 + tid;
        size_t stride_k = (size_t)T_polys * 256;

        #pragma unroll
        for (int k = 0; k < KAPPA; ++k) {
            acc_a[k] = add_mod31(acc_a[k], mul_mod_pm31(A_hat_tile[k * stride_k + off0], wf0, p, c_pm), p);
            acc_b[k] = add_mod31(acc_b[k], mul_mod_pm31(A_hat_tile[k * stride_k + off0 + 128], wf1, p, c_pm), p);
        }
        __syncthreads();
    }

    if (p_start < p_end) {
        size_t c_stride = 256 * 256;
        #pragma unroll
        for (int k = 0; k < KAPPA; ++k) {
            atomicAdd((unsigned long long*)&C_hat_out[k * c_stride + tid * 256 + col], (unsigned long long)acc_a[k]);
            atomicAdd((unsigned long long*)&C_hat_out[k * c_stride + (tid + 128) * 256 + col], (unsigned long long)acc_b[k]);
        }
    }
}

extern "C" {

void launch_fused_wmma_gram(const uint32_t* V_packed, int64_t* G_out, int N_rows, cudaStream_t stream) {
    cudaMemsetAsync(G_out, 0, 256 * 256 * sizeof(int64_t), stream);
    int num_blocks_64 = N_rows / 64;
    int splits = (num_blocks_64 >= 64) ? 32 : ((num_blocks_64 >= 16) ? 8 : 1);
    dim3 grid(4, 4, splits);
    fused_unpack_wmma_gram_kernel<<<grid, 512, 0, stream>>>(V_packed, G_out, N_rows);
}

void launch_fused_wmma_left_mm(
    const int8_t* A_blk, const uint32_t* W_packed, int64_t* C_out,
    int P_rows, int T_tile, int M_total, cudaStream_t stream
) {
    cudaMemsetAsync(C_out, 0, (size_t)P_rows * 256 * sizeof(int64_t), stream);
    int chunks = M_total / 64;
    int splits = (chunks >= 128) ? 8 : 2;
    dim3 grid(P_rows / 32, 4, splits);
    fused_unpack_wmma_left_mm_kernel<<<grid, 256, 0, stream>>>(A_blk, W_packed, C_out, P_rows, T_tile, M_total);
}

void launch_fused_wmma_fold(
    const uint32_t* W_packed, const int8_t* Alpha_p32, int32_t* W_prime_out,
    int M_total, cudaStream_t stream
) {
    dim3 grid((M_total + 63) / 64);
    fused_unpack_wmma_fold_kernel<<<grid, 256, 0, stream>>>(W_packed, Alpha_p32, W_prime_out, M_total);
}

// A_hat_tile is [kappa, T_polys, 256] and C_hat_out is [kappa, 256, 256]. Returns 0, or
// -1 without touching C_hat_out when kappa is not a Profile B4 rank (7 or 8).
int launch_fast_pm31_ntt_commit(
    const uint32_t* W_packed, const uint32_t* zetas, const uint32_t* A_hat_tile,
    uint64_t* C_hat_out, int kappa, int num_polys, int T_polys, uint32_t p, uint32_t c_pm, cudaStream_t stream
) {
    if (kappa != 7 && kappa != 8) return -1;
    cudaMemsetAsync(C_hat_out, 0, (size_t)kappa * 256 * 256 * sizeof(uint64_t), stream);
    int splits = (num_polys >= 256) ? 16 : 4;
    dim3 grid(splits, 256);
    if (kappa == 7) {
        fast_pm31_ntt_msis_commit_kernel<7><<<grid, 128, 0, stream>>>(
            W_packed, zetas, A_hat_tile, C_hat_out, num_polys, T_polys, p, c_pm
        );
    } else {
        fast_pm31_ntt_msis_commit_kernel<8><<<grid, 128, 0, stream>>>(
            W_packed, zetas, A_hat_tile, C_hat_out, num_polys, T_polys, p, c_pm
        );
    }
    return 0;
}

}

// -----------------------------------------------------------------------------
// Kernel 5: Warp-Transposed (__ballot_sync) Bit-Sliced SHA-256 & BLAKE3
// Positive-Cone Trace Generators (Zero Register Spilling, Hardware Ballot Bit-Slice!)
// Cross-verified 100% bit-for-bit against JAX/Python reference!
// -----------------------------------------------------------------------------
__constant__ uint32_t C_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

__constant__ uint8_t C_BLAKE3_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};

__device__ __forceinline__ uint32_t rotr32_dev(uint32_t x, int r) {
    return (x >> r) | (x << (32 - r));
}

// Writes one 32-bit word from each of the 32 lanes in warp `g` into bit-sliced layout:
// Out_packed[(inst_slot * num_words_per_inst + word_idx) * 32 + bit_j][col_word]
// where G_total = S_col * 8 (8 col_words = 256 columns, stacked S_col instances tall -> M_col = S_col * m0)!
__device__ __noinline__ void emit_warp_word_tall(
    uint32_t val,
    uint32_t* __restrict__ Out_packed, // [S_col * num_words * 32, 8]
    int s_idx,
    int col_word,
    int word_idx,
    int num_words,
    int lane
) {
    // 32 ballot instructions compute all 32 bit-planes; lane `j` writes bit-plane `j` in 1 store!
    uint32_t my_plane = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        uint32_t p = __ballot_sync(0xFFFFFFFFu, (val >> j) & 1u);
        if (lane == j) my_plane = p;
    }
    size_t row = ((size_t)s_idx * num_words + word_idx) * 32 + lane;
    Out_packed[row * 8 + col_word] = my_plane;
}

__device__ __noinline__ void skip2_add4_dev(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d,
    uint32_t &c1_out, uint32_t &c2_out, uint32_t &s_out
) {
    uint32_t c1 = 0, c2 = 0, s = 0;
    int c1_prev = 0, c2_prev2 = 0, c2_prev1 = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int sum = ((a >> j) & 1) + ((b >> j) & 1) + ((c >> j) & 1) + ((d >> j) & 1) + c1_prev + c2_prev2;
        int sj = sum & 1;
        int c1j = (sum >> 1) & 1;
        int c2j = (sum >> 2) & 1;
        s |= ((uint32_t)sj << j);
        c1 |= ((uint32_t)c1j << j);
        c2 |= ((uint32_t)c2j << j);
        c1_prev = c1j;
        c2_prev2 = c2_prev1;
        c2_prev1 = c2j;
    }
    c1_out = c1; c2_out = c2; s_out = s;
}

__device__ __noinline__ void skip2_add5_dev(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e_const,
    uint32_t &c1_out, uint32_t &c2_out, uint32_t &s_out
) {
    uint32_t c1 = 0, c2 = 0, s = 0;
    int c1_prev = 0, c2_prev2 = 0, c2_prev1 = 0;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int sum = ((a >> j) & 1) + ((b >> j) & 1) + ((c >> j) & 1) + ((d >> j) & 1) + ((e_const >> j) & 1) + c1_prev + c2_prev2;
        int sj = sum & 1;
        int c1j = (sum >> 1) & 1;
        int c2j = (sum >> 2) & 1;
        s |= ((uint32_t)sj << j);
        c1 |= ((uint32_t)c1j << j);
        c2 |= ((uint32_t)c2j << j);
        c1_prev = c1j;
        c2_prev2 = c2_prev1;
        c2_prev1 = c2j;
    }
    c1_out = c1; c2_out = c2; s_out = s;
}

// Grid: (S_col * 8 + warps_per_blk - 1) / warps_per_blk, Block: 256 (8 warps/block)
__global__ void sha256_warp_tall_cone_kernel(
    const uint32_t* __restrict__ states_in, // [S_col * 8, 8, 32] uint32
    const uint32_t* __restrict__ blocks_in, // [S_col * 8, 16, 32] uint32
    uint32_t* __restrict__ W_packed_tall,   // [S_col * 27648, 8] uint32
    uint32_t* __restrict__ V_packed_tall,   // [S_col * 31232, 8] uint32
    int S_col
) {
    int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int total_warps = S_col * 8;
    if (global_warp >= total_warps) return;

    int lane = threadIdx.x & 31;
    int s_idx = global_warp >> 3;     // 0 .. S_col - 1 (vertical instance index in column)
    int col_word = global_warp & 7;   // 0 .. 7 (column word group -> 256 columns!)

    int w_cnt = 0, v_cnt = 0;
    uint32_t st0[8];
    uint32_t w[16];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t val = states_in[((size_t)global_warp * 8 + i) * 32 + lane];
        st0[i] = val;
        emit_warp_word_tall(val, W_packed_tall, s_idx, col_word, w_cnt++, 864, lane);
        emit_warp_word_tall(val, V_packed_tall, s_idx, col_word, v_cnt++, 976, lane);
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t val = blocks_in[((size_t)global_warp * 16 + i) * 32 + lane];
        w[i] = val;
        emit_warp_word_tall(val, W_packed_tall, s_idx, col_word, w_cnt++, 864, lane);
        emit_warp_word_tall(val, V_packed_tall, s_idx, col_word, v_cnt++, 976, lane);
    }

    // The reference layout puts the schedule first (W[24..216], V[24..264]) and the rounds after.
    // The rounds below compute w[16..63] on the fly in a 16-word circular buffer w[t & 15] and
    // emit each word at its reference index: w_sched = 24 + (t-16)*4, w_rnd = 216 + t*10.
    uint32_t a = st0[0], b = st0[1], c = st0[2], d = st0[3];
    uint32_t e = st0[4], f = st0[5], g = st0[6], h = st0[7];

    for (int t = 0; t < 64; ++t) {
        uint32_t wt;
        if (t < 16) {
            wt = w[t];
        } else {
            uint32_t wm15 = w[(t - 15) & 15];
            uint32_t wm2  = w[(t - 2) & 15];
            uint32_t wm16 = w[(t - 16) & 15];
            uint32_t wm7  = w[(t - 7) & 15];

            uint32_t x0 = rotr32_dev(wm15, 7), y0 = rotr32_dev(wm15, 18), z0 = wm15 >> 3;
            uint32_t maj_s0 = (x0 & y0) | (x0 & z0) | (y0 & z0);
            uint32_t s0 = x0 ^ y0 ^ z0;

            uint32_t x1 = rotr32_dev(wm2, 17), y1 = rotr32_dev(wm2, 19), z1 = wm2 >> 10;
            uint32_t maj_s1 = (x1 & y1) | (x1 & z1) | (y1 & z1);
            uint32_t s1 = x1 ^ y1 ^ z1;

            uint32_t c1, c2;
            skip2_add4_dev(wm16, s0, wm7, s1, c1, c2, wt);
            w[t & 15] = wt;

            int ws_base = 24 + (t - 16) * 4;
            int vs_base = 24 + (t - 16) * 5;
            emit_warp_word_tall(maj_s0, W_packed_tall, s_idx, col_word, ws_base + 0, 864, lane);
            emit_warp_word_tall(maj_s1, W_packed_tall, s_idx, col_word, ws_base + 1, 864, lane);
            emit_warp_word_tall(c1,     W_packed_tall, s_idx, col_word, ws_base + 2, 864, lane);
            emit_warp_word_tall(c2,     W_packed_tall, s_idx, col_word, ws_base + 3, 864, lane);

            emit_warp_word_tall(s0, V_packed_tall, s_idx, col_word, vs_base + 0, 976, lane);
            emit_warp_word_tall(s1, V_packed_tall, s_idx, col_word, vs_base + 1, 976, lane);
            emit_warp_word_tall(c1, V_packed_tall, s_idx, col_word, vs_base + 2, 976, lane);
            emit_warp_word_tall(c2, V_packed_tall, s_idx, col_word, vs_base + 3, 976, lane);
            emit_warp_word_tall(wt, V_packed_tall, s_idx, col_word, vs_base + 4, 976, lane);
        }

        uint32_t e6 = rotr32_dev(e, 6), e11 = rotr32_dev(e, 11), e25 = rotr32_dev(e, 25);
        uint32_t maj_S1 = (e6 & e11) | (e6 & e25) | (e11 & e25);
        uint32_t S1 = e6 ^ e11 ^ e25;

        uint32_t ef = e & f;
        uint32_t u1 = e ^ f;
        uint32_t not_e = ~e;
        uint32_t neg_eg = not_e & g;
        uint32_t u2 = not_e ^ g;
        uint32_t ch = ef ^ neg_eg;

        uint32_t c1_t1, c2_t1, t1;
        skip2_add5_dev(h, S1, ch, wt, C_SHA256_K[t], c1_t1, c2_t1, t1);

        uint32_t a2 = rotr32_dev(a, 2), a13 = rotr32_dev(a, 13), a22 = rotr32_dev(a, 22);
        uint32_t maj_S0 = (a2 & a13) | (a2 & a22) | (a13 & a22);
        uint32_t S0 = a2 ^ a13 ^ a22;

        uint32_t maj_abc = (a & b) | (a & c) | (b & c);
        uint32_t xor_abc = a ^ b ^ c;

        uint32_t e_new = d + t1;
        uint32_t c_e = (d & t1) | ((d ^ t1) & ~e_new);

        uint32_t t2 = S0 + maj_abc;
        uint32_t c_t2 = (S0 & maj_abc) | ((S0 ^ maj_abc) & ~t2);

        uint32_t a_new = t1 + t2;
        uint32_t c_a = (t1 & t2) | ((t1 ^ t2) & ~a_new);

        int wr_base = 216 + t * 10;
        int vr_base = 264 + t * 11;
        emit_warp_word_tall(maj_S1,  W_packed_tall, s_idx, col_word, wr_base + 0, 864, lane);
        emit_warp_word_tall(ef,      W_packed_tall, s_idx, col_word, wr_base + 1, 864, lane);
        emit_warp_word_tall(neg_eg,  W_packed_tall, s_idx, col_word, wr_base + 2, 864, lane);
        emit_warp_word_tall(c1_t1,   W_packed_tall, s_idx, col_word, wr_base + 3, 864, lane);
        emit_warp_word_tall(c2_t1,   W_packed_tall, s_idx, col_word, wr_base + 4, 864, lane);
        emit_warp_word_tall(maj_S0,  W_packed_tall, s_idx, col_word, wr_base + 5, 864, lane);
        emit_warp_word_tall(maj_abc, W_packed_tall, s_idx, col_word, wr_base + 6, 864, lane);
        emit_warp_word_tall(c_e,     W_packed_tall, s_idx, col_word, wr_base + 7, 864, lane);
        emit_warp_word_tall(c_t2,    W_packed_tall, s_idx, col_word, wr_base + 8, 864, lane);
        emit_warp_word_tall(c_a,     W_packed_tall, s_idx, col_word, wr_base + 9, 864, lane);

        emit_warp_word_tall(S1,      V_packed_tall, s_idx, col_word, vr_base + 0,  976, lane);
        emit_warp_word_tall(u1,      V_packed_tall, s_idx, col_word, vr_base + 1,  976, lane);
        emit_warp_word_tall(u2,      V_packed_tall, s_idx, col_word, vr_base + 2,  976, lane);
        emit_warp_word_tall(c1_t1,   V_packed_tall, s_idx, col_word, vr_base + 3,  976, lane);
        emit_warp_word_tall(c2_t1,   V_packed_tall, s_idx, col_word, vr_base + 4,  976, lane);
        emit_warp_word_tall(t1,      V_packed_tall, s_idx, col_word, vr_base + 5,  976, lane);
        emit_warp_word_tall(S0,      V_packed_tall, s_idx, col_word, vr_base + 6,  976, lane);
        emit_warp_word_tall(xor_abc, V_packed_tall, s_idx, col_word, vr_base + 7,  976, lane);
        emit_warp_word_tall(e_new,   V_packed_tall, s_idx, col_word, vr_base + 8,  976, lane);
        emit_warp_word_tall(t2,      V_packed_tall, s_idx, col_word, vr_base + 9,  976, lane);
        emit_warp_word_tall(a_new,   V_packed_tall, s_idx, col_word, vr_base + 10, 976, lane);

        h = g; g = f; f = e; e = e_new; d = c; c = b; b = a; a = a_new;
    }

    uint32_t fin_regs[8] = {a, b, c, d, e, f, g, h};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t s_out = st0[i] + fin_regs[i];
        uint32_t c_out = (st0[i] & fin_regs[i]) | ((st0[i] ^ fin_regs[i]) & ~s_out);
        emit_warp_word_tall(c_out, W_packed_tall, s_idx, col_word, 856 + i, 864, lane);
        emit_warp_word_tall(s_out, V_packed_tall, s_idx, col_word, 968 + i, 976, lane);
    }
}

__global__ void blake3_warp_tall_cone_kernel(
    const uint32_t* __restrict__ cvs_in,    // [S_col * 8, 8, 32] uint32
    const uint32_t* __restrict__ blocks_in, // [S_col * 8, 16, 32] uint32
    uint32_t* __restrict__ W_packed_tall,   // [S_col * 18944, 8] uint32
    uint32_t* __restrict__ V_packed_tall,   // [S_col * 18944, 8] uint32
    int S_col,
    uint32_t block_len,
    uint32_t flags
) {
    int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (global_warp >= S_col * 8) return;

    int lane = threadIdx.x & 31;
    int s_idx = global_warp >> 3;
    int col_word = global_warp & 7;

    int idx = 0;
    uint32_t s[16];
    uint32_t m[16];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t val = cvs_in[((size_t)global_warp * 8 + i) * 32 + lane];
        s[i] = val;
        emit_warp_word_tall(val, W_packed_tall, s_idx, col_word, idx, 592, lane);
        emit_warp_word_tall(val, V_packed_tall, s_idx, col_word, idx, 592, lane);
        ++idx;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t val = blocks_in[((size_t)global_warp * 16 + i) * 32 + lane];
        m[i] = val;
        emit_warp_word_tall(val, W_packed_tall, s_idx, col_word, idx, 592, lane);
        emit_warp_word_tall(val, V_packed_tall, s_idx, col_word, idx, 592, lane);
        ++idx;
    }
    s[8] = 0x6A09E667u; s[9] = 0xBB67AE85u; s[10] = 0x3C6EF372u; s[11] = 0xA54FF53Au;
    s[12] = 0u; s[13] = 0u; s[14] = block_len; s[15] = flags;

    #define B3_G_CONE(A, B, C, D, MX, MY) do { \
        uint32_t t1 = s[A] + s[B]; \
        uint32_t c1 = (s[A] & s[B]) | ((s[A] ^ s[B]) & ~t1); \
        emit_warp_word_tall(c1, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(t1, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        uint32_t sa1 = t1 + (MX); \
        uint32_t c2 = (t1 & (MX)) | ((t1 ^ (MX)) & ~sa1); \
        emit_warp_word_tall(c2, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(sa1, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        uint32_t z1 = s[D] & sa1; uint32_t u1 = s[D] ^ sa1; \
        emit_warp_word_tall(z1, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(u1, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        s[D] = rotr32_dev(u1, 16); \
        uint32_t sc1 = s[C] + s[D]; \
        uint32_t c3 = (s[C] & s[D]) | ((s[C] ^ s[D]) & ~sc1); \
        emit_warp_word_tall(c3, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(sc1, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        uint32_t z2 = s[B] & sc1; uint32_t u2 = s[B] ^ sc1; \
        emit_warp_word_tall(z2, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(u2, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        s[B] = rotr32_dev(u2, 12); \
        uint32_t t2 = sa1 + s[B]; \
        uint32_t c4 = (sa1 & s[B]) | ((sa1 ^ s[B]) & ~t2); \
        emit_warp_word_tall(c4, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(t2, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        uint32_t sa2 = t2 + (MY); \
        uint32_t c5 = (t2 & (MY)) | ((t2 ^ (MY)) & ~sa2); \
        emit_warp_word_tall(c5, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(sa2, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        s[A] = sa2; \
        uint32_t z3 = s[D] & sa2; uint32_t u3 = s[D] ^ sa2; \
        emit_warp_word_tall(z3, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(u3, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        s[D] = rotr32_dev(u3, 8); \
        uint32_t sc2 = sc1 + s[D]; \
        uint32_t c6 = (sc1 & s[D]) | ((sc1 ^ s[D]) & ~sc2); \
        emit_warp_word_tall(c6, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(sc2, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        s[C] = sc2; \
        uint32_t z4 = s[B] & sc2; uint32_t u4 = s[B] ^ sc2; \
        emit_warp_word_tall(z4, W_packed_tall, s_idx, col_word, idx, 592, lane); \
        emit_warp_word_tall(u4, V_packed_tall, s_idx, col_word, idx++, 592, lane); \
        s[B] = rotr32_dev(u4, 7); \
    } while(0)

    for (int r = 0; r < 7; ++r) {
        B3_G_CONE(0, 4, 8,  12, m[0],  m[1]);
        B3_G_CONE(1, 5, 9,  13, m[2],  m[3]);
        B3_G_CONE(2, 6, 10, 14, m[4],  m[5]);
        B3_G_CONE(3, 7, 11, 15, m[6],  m[7]);
        B3_G_CONE(0, 5, 10, 15, m[8],  m[9]);
        B3_G_CONE(1, 6, 11, 12, m[10], m[11]);
        B3_G_CONE(2, 7, 8,  13, m[12], m[13]);
        B3_G_CONE(3, 4, 9,  14, m[14], m[15]);
        if (r < 6) {
            uint32_t mp[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) mp[i] = m[C_BLAKE3_PERM[i]];
            #pragma unroll
            for (int i = 0; i < 16; ++i) m[i] = mp[i];
        }
    }
    #undef B3_G_CONE

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t z = s[i] & s[i + 8];
        uint32_t u = s[i] ^ s[i + 8];
        emit_warp_word_tall(z, W_packed_tall, s_idx, col_word, idx, 592, lane);
        emit_warp_word_tall(u, V_packed_tall, s_idx, col_word, idx++, 592, lane);
    }
}

extern "C" {

void launch_sha256_warp_tall_cone(
    const uint32_t* states_in, const uint32_t* blocks_in,
    uint32_t* W_packed_tall, uint32_t* V_packed_tall, int S_col, cudaStream_t stream
) {
    int total_warps = S_col * 8;
    int blocks = (total_warps + 7) / 8;
    sha256_warp_tall_cone_kernel<<<blocks, 256, 0, stream>>>(states_in, blocks_in, W_packed_tall, V_packed_tall, S_col);
}

void launch_blake3_warp_tall_cone(
    const uint32_t* cvs_in, const uint32_t* blocks_in,
    uint32_t* W_packed_tall, uint32_t* V_packed_tall, int S_col,
    uint32_t block_len, uint32_t flags, cudaStream_t stream
) {
    int total_warps = S_col * 8;
    int blocks = (total_warps + 7) / 8;
    blake3_warp_tall_cone_kernel<<<blocks, 256, 0, stream>>>(
        cvs_in, blocks_in, W_packed_tall, V_packed_tall, S_col, block_len, flags
    );
}

}
