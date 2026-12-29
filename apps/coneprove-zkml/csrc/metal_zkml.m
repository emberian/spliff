#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static NSString *const kMetalZkmlShaderSource = @"\n"
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct GramParams {\n"
"    uint n_u128;\n"
"    uint k_cols;\n"
"    uint n_blocks;\n"
"    uint grid_x;\n"
"};\n"
"\n"
"// Coalesced 4x4 register-blocked Positive-Cone Gram popcount kernel\n"
"kernel void gram_coalesced(\n"
"    device const uint4 *chunks [[buffer(0)]],\n"
"    device atomic_uint *z_out  [[buffer(1)]],\n"
"    constant GramParams &p     [[buffer(2)]],\n"
"    uint tid                   [[thread_index_in_threadgroup]],\n"
"    uint3 tgid                 [[threadgroup_position_in_grid]]\n"
") {\n"
"    uint b_idx = tgid.y, bi = 0, bj = 0, cnt = 0;\n"
"    for (uint r = 0; r < p.n_blocks; r++) {\n"
"        uint row_len = p.n_blocks - r;\n"
"        if (b_idx < cnt + row_len) {\n"
"            bi = r;\n"
"            bj = r + (b_idx - cnt);\n"
"            break;\n"
"        }\n"
"        cnt += row_len;\n"
"    }\n"
"\n"
"    uint acc[4][4] = {{0}};\n"
"    uint chunk_per_tg = (p.n_u128 + p.grid_x - 1) / p.grid_x;\n"
"    uint k_start = tgid.x * chunk_per_tg;\n"
"    uint k_end = min(k_start + chunk_per_tg, p.n_u128);\n"
"\n"
"    for (uint k = k_start + tid; k < k_end; k += 256) {\n"
"        uint4 va[4], vb[4];\n"
"        for (uint a = 0; a < 4; a++) va[a] = chunks[(bi * 4 + a) * p.n_u128 + k];\n"
"        if (bi == bj) {\n"
"            for (uint a = 0; a < 4; a++)\n"
"                for (uint b = a; b < 4; b++) {\n"
"                    uint4 pc = popcount(va[a] & va[b]);\n"
"                    acc[a][b] += pc.x + pc.y + pc.z + pc.w;\n"
"                }\n"
"        } else {\n"
"            for (uint b = 0; b < 4; b++) vb[b] = chunks[(bj * 4 + b) * p.n_u128 + k];\n"
"            for (uint a = 0; a < 4; a++)\n"
"                for (uint b = 0; b < 4; b++) {\n"
"                    uint4 pc = popcount(va[a] & vb[b]);\n"
"                    acc[a][b] += pc.x + pc.y + pc.z + pc.w;\n"
"                }\n"
"        }\n"
"    }\n"
"\n"
"    for (uint a = 0; a < 4; a++)\n"
"        for (uint b = 0; b < 4; b++) {\n"
"            if (bi == bj && b < a) continue;\n"
"            uint s = simd_sum(acc[a][b]);\n"
"            if (simd_is_first())\n"
"                atomic_fetch_add_explicit(&z_out[(bi * 4 + a) * p.k_cols + (bj * 4 + b)], s, memory_order_relaxed);\n"
"        }\n"
"}\n"
"\n"
"struct ProjParams {\n"
"    uint n_u128_col;\n"
"    uint m_blocks;\n"
"};\n"
"\n"
"kernel void proj_bin1_block(\n"
"    device const uint4 *w_cols   [[buffer(0)]],\n"
"    constant uint4 *nz1          [[buffer(1)]],\n"
"    constant uint4 *neg1         [[buffer(2)]],\n"
"    constant int *neg1_pop       [[buffer(3)]],\n"
"    device short *u_out          [[buffer(4)]],\n"
"    constant ProjParams &p       [[buffer(5)]],\n"
"    uint tid                     [[thread_index_in_threadgroup]],\n"
"    uint3 tgid                   [[threadgroup_position_in_grid]]\n"
") {\n"
"    uint blk = tgid.x;\n"
"    uint col = tgid.y;\n"
"    uint base = col * p.n_u128_col + blk * 32;\n"
"    uint rem = (blk * 32 < p.n_u128_col) ? min(32u, p.n_u128_col - blk * 32) : 0u;\n"
"    uint acc = 0;\n"
"    uint mask_base = tid * 32;\n"
"    for (uint u = 0; u < rem; u++) {\n"
"        uint4 wv = w_cols[base + u];\n"
"        uint4 x = (wv & nz1[mask_base + u]) ^ neg1[mask_base + u];\n"
"        uint4 pc = popcount(x);\n"
"        acc += pc.x + pc.y + pc.z + pc.w;\n"
"    }\n"
"    for (uint u = rem; u < 32; u++) {\n"
"        uint4 pc = popcount(neg1[mask_base + u]);\n"
"        acc += pc.x + pc.y + pc.z + pc.w;\n"
"    }\n"
"    int val = int(acc) - neg1_pop[tid];\n"
"    u_out[(col * p.m_blocks + blk) * 256 + tid] = short(val);\n"
"}\n"
"\n"
"struct FoldParams {\n"
"    uint m_rows;\n"
"    uint n_u32_col;\n"
"    uint k_cols;\n"
"    uint tau1;\n"
"};\n"
"\n"
"kernel void fold_int8(\n"
"    device const uint *w_u32     [[buffer(0)]],\n"
"    device const char *alpha     [[buffer(1)]],\n"
"    device short *w_out          [[buffer(2)]],\n"
"    constant FoldParams &p       [[buffer(3)]],\n"
"    uint gid                     [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= p.m_rows) return;\n"
"    uint word_idx = gid >> 5;\n"
"    uint bit_mask = 1u << (gid & 31u);\n"
"    short acc[18] = {0};\n"
"    uint tau = p.tau1;\n"
"    for (uint a = 0; a < p.k_cols; a++) {\n"
"        uint w = w_u32[a * p.n_u32_col + word_idx];\n"
"        if (w & bit_mask) {\n"
"            uint a_base = a * tau;\n"
"            for (uint j = 0; j < tau; j++) {\n"
"                acc[j] += short(alpha[a_base + j]);\n"
"            }\n"
"        }\n"
"    }\n"
"    for (uint j = 0; j < tau; j++) {\n"
"        w_out[j * p.m_rows + gid] = acc[j];\n"
"    }\n"
"}\n"
"\n"
"struct NttCommitParams {\n"
"    uint r_col;\n"
"    uint n_u32_col;\n"
"    uint k_cols;\n"
"    uint num_tiles;\n"
"    uint p1;\n"
"    uint p2;\n"
"};\n"
"\n"
"inline uint mul_mod31(uint x, uint w, uint w_shoup, uint p) {\n"
"    uint q = uint((ulong(x) * ulong(w_shoup)) >> 32);\n"
"    uint t = x * w - q * p;\n"
"    return (t >= p) ? (t - p) : t;\n"
"}\n"
"\n"
"kernel void ntt256_commit(\n"
"    device const uint *w_u32       [[buffer(0)]],\n"
"    device const uint *a_ntt1      [[buffer(1)]],\n"
"    device const uint *a_ntt2      [[buffer(2)]],\n"
"    constant uint *zeta1           [[buffer(3)]],\n"
"    constant uint *zeta1_shoup     [[buffer(4)]],\n"
"    constant uint *zeta2           [[buffer(5)]],\n"
"    constant uint *zeta2_shoup     [[buffer(6)]],\n"
"    device uint *partial_c1        [[buffer(7)]],\n"
"    device uint *partial_c2        [[buffer(8)]],\n"
"    constant NttCommitParams &par  [[buffer(9)]],\n"
"    uint tid                       [[thread_index_in_threadgroup]],\n"
"    uint3 tgid                     [[threadgroup_position_in_grid]]\n"
") {\n"
"    threadgroup uint s1[256];\n"
"    threadgroup uint s2[256];\n"
"\n"
"    uint tile_idx = tgid.x;\n"
"    uint col = tgid.y;\n"
"    uint chunk = (par.r_col + par.num_tiles - 1) / par.num_tiles;\n"
"    uint r_start = tile_idx * chunk;\n"
"    uint r_end = min(r_start + chunk, par.r_col);\n"
"\n"
"    uint p1 = par.p1;\n"
"    uint p2 = par.p2;\n"
"    ulong acc1[4] = {0, 0, 0, 0};\n"
"    ulong acc2[4] = {0, 0, 0, 0};\n"
"\n"
"    bool is_p2 = (tid >= 128u);\n"
"    uint half_tid = tid & 127u;\n"
"\n"
"    uint step_cnt = 0;\n"
"    for (uint r = r_start; r < r_end; r++) {\n"
"        uint word_idx = r * 8u + (tid >> 5);\n"
"        uint bit = 0u;\n"
"        if (word_idx < par.n_u32_col) {\n"
"            bit = (w_u32[col * par.n_u32_col + word_idx] >> (tid & 31u)) & 1u;\n"
"        }\n"
"        s1[tid] = bit;\n"
"        s2[tid] = bit;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"        for (uint lvl = 0; lvl < 8; lvl++) {\n"
"            uint len = 128u >> lvl;\n"
"            uint grp = half_tid >> (7u - lvl);\n"
"            uint off = half_tid & (len - 1u);\n"
"            uint idx0 = (grp << (8u - lvl)) + off;\n"
"            uint idx1 = idx0 + len;\n"
"            uint k = (1u << lvl) + grp;\n"
"            if (!is_p2) {\n"
"                uint u = s1[idx0];\n"
"                uint v = mul_mod31(s1[idx1], zeta1[k], zeta1_shoup[k], p1);\n"
"                uint sum = u + v;\n"
"                s1[idx0] = (sum >= p1) ? (sum - p1) : sum;\n"
"                s1[idx1] = (u >= v) ? (u - v) : (u + p1 - v);\n"
"            } else {\n"
"                uint u = s2[idx0];\n"
"                uint v = mul_mod31(s2[idx1], zeta2[k], zeta2_shoup[k], p2);\n"
"                uint sum = u + v;\n"
"                s2[idx0] = (sum >= p2) ? (sum - p2) : sum;\n"
"                s2[idx1] = (u >= v) ? (u - v) : (u + p2 - v);\n"
"            }\n"
"            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        }\n"
"\n"
"        ulong w1 = ulong(s1[tid]);\n"
"        ulong w2 = ulong(s2[tid]);\n"
"        for (uint row = 0; row < 4; row++) {\n"
"            uint a_idx = (r * 4u + row) * 256u + tid;\n"
"            acc1[row] += ulong(a_ntt1[a_idx]) * w1;\n"
"            acc2[row] += ulong(a_ntt2[a_idx]) * w2;\n"
"        }\n"
"        step_cnt++;\n"
"        if (step_cnt == 4u) {\n"
"            for (uint row = 0; row < 4; row++) {\n"
"                acc1[row] %= ulong(p1);\n"
"                acc2[row] %= ulong(p2);\n"
"            }\n"
"            step_cnt = 0;\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"\n"
"    uint out_base = ((tile_idx * par.k_cols + col) * 4u) * 256u + tid;\n"
"    for (uint row = 0; row < 4; row++) {\n"
"        partial_c1[out_base + row * 256u] = uint(acc1[row] % ulong(p1));\n"
"        partial_c2[out_base + row * 256u] = uint(acc2[row] % ulong(p2));\n"
"    }\n"
"}\n";

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pso_gram;
    id<MTLComputePipelineState> pso_proj;
    id<MTLComputePipelineState> pso_fold;
    id<MTLComputePipelineState> pso_commit;
    char device_name[128];
} MetalCtx;

typedef struct {
    uint32_t n_u128;
    uint32_t k_cols;
    uint32_t n_blocks;
    uint32_t grid_x;
} CGramParams;

typedef struct {
    uint32_t n_u128_col;
    uint32_t m_blocks;
} CProjParams;

typedef struct {
    uint32_t m_rows;
    uint32_t n_u32_col;
    uint32_t k_cols;
    uint32_t tau1;
} CFoldParams;

typedef struct {
    uint32_t r_col;
    uint32_t n_u32_col;
    uint32_t k_cols;
    uint32_t num_tiles;
    uint32_t p1;
    uint32_t p2;
} CNttCommitParams;

static size_t round_up_page(size_t len) {
    const size_t page = 16384;
    if (len == 0) return page;
    return (len + page - 1) & ~(page - 1);
}

void *metal_ctx_create(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return NULL;
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMetalZkmlShaderSource options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[metal_zkml] Shader compile error: %s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }
        id<MTLFunction> fn_gram = [lib newFunctionWithName:@"gram_coalesced"];
        id<MTLFunction> fn_proj = [lib newFunctionWithName:@"proj_bin1_block"];
        id<MTLFunction> fn_fold = [lib newFunctionWithName:@"fold_int8"];
        id<MTLFunction> fn_commit = [lib newFunctionWithName:@"ntt256_commit"];
        if (!fn_gram || !fn_proj || !fn_fold || !fn_commit) return NULL;

        MetalCtx *ctx = (MetalCtx *)calloc(1, sizeof(MetalCtx));
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->pso_gram = [dev newComputePipelineStateWithFunction:fn_gram error:&err];
        ctx->pso_proj = [dev newComputePipelineStateWithFunction:fn_proj error:&err];
        ctx->pso_fold = [dev newComputePipelineStateWithFunction:fn_fold error:&err];
        ctx->pso_commit = [dev newComputePipelineStateWithFunction:fn_commit error:&err];
        if (!ctx->pso_gram || !ctx->pso_proj || !ctx->pso_fold || !ctx->pso_commit) {
            free(ctx);
            return NULL;
        }
        snprintf(ctx->device_name, sizeof(ctx->device_name), "%s", [[dev name] UTF8String]);
        return ctx;
    }
}

const char *metal_ctx_device_name(const void *ctx_ptr) {
    if (!ctx_ptr) return "none";
    return ((const MetalCtx *)ctx_ptr)->device_name;
}

void metal_ctx_destroy(void *ctx_ptr) {
    if (!ctx_ptr) return;
    @autoreleasepool {
        MetalCtx *ctx = (MetalCtx *)ctx_ptr;
        ctx->pso_gram = nil;
        ctx->pso_proj = nil;
        ctx->pso_fold = nil;
        ctx->pso_commit = nil;
        ctx->queue = nil;
        ctx->device = nil;
        free(ctx);
    }
}

int metal_run_gram(
    void *ctx_ptr,
    void *v_ptr,
    size_t v_bytes_aligned,
    void *z_out_ptr,
    size_t z_bytes_aligned,
    uint32_t n_u128,
    uint32_t k_cols
) {
    @autoreleasepool {
        MetalCtx *ctx = (MetalCtx *)ctx_ptr;
        memset(z_out_ptr, 0, k_cols * k_cols * sizeof(uint32_t));

        id<MTLBuffer> buf_v = [ctx->device newBufferWithBytesNoCopy:v_ptr
                                                             length:round_up_page(v_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        id<MTLBuffer> buf_z = [ctx->device newBufferWithBytesNoCopy:z_out_ptr
                                                             length:round_up_page(z_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        if (!buf_v || !buf_z) return -1;

        uint32_t n_blocks = k_cols / 4;
        uint32_t num_pairs = (n_blocks * (n_blocks + 1)) / 2;
        uint32_t grid_x = (k_cols <= 64) ? 64 : 16;
        if (n_u128 < grid_x * 256) {
            grid_x = (n_u128 + 255) / 256;
            if (grid_x == 0) grid_x = 1;
        }

        CGramParams p = { n_u128, k_cols, n_blocks, grid_x };
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_gram];
        [enc setBuffer:buf_v offset:0 atIndex:0];
        [enc setBuffer:buf_z offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, num_pairs, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return ([cmd status] == MTLCommandBufferStatusCompleted) ? 0 : -2;
    }
}

int metal_run_proj_and_gram(
    void *ctx_ptr,
    void *w_ptr,
    size_t w_bytes_aligned,
    const void *nz1_ptr,
    const void *neg1_ptr,
    const void *neg1_pop_ptr,
    void *u_out_ptr,
    size_t u_bytes_aligned,
    uint32_t n_u128_col,
    uint32_t m_blocks,
    void *v_ptr,
    size_t v_bytes_aligned,
    void *z_out_ptr,
    size_t z_bytes_aligned,
    uint32_t v_n_u128,
    uint32_t k_cols
) {
    @autoreleasepool {
        MetalCtx *ctx = (MetalCtx *)ctx_ptr;
        memset(z_out_ptr, 0, k_cols * k_cols * sizeof(uint32_t));

        id<MTLBuffer> buf_w = [ctx->device newBufferWithBytesNoCopy:w_ptr
                                                             length:round_up_page(w_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        id<MTLBuffer> buf_nz1 = [ctx->device newBufferWithBytes:nz1_ptr
                                                         length:256 * 32 * 16
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_neg1 = [ctx->device newBufferWithBytes:neg1_ptr
                                                          length:256 * 32 * 16
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_pop = [ctx->device newBufferWithBytes:neg1_pop_ptr
                                                         length:256 * sizeof(int32_t)
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_u = [ctx->device newBufferWithBytesNoCopy:u_out_ptr
                                                             length:round_up_page(u_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        id<MTLBuffer> buf_v = [ctx->device newBufferWithBytesNoCopy:v_ptr
                                                             length:round_up_page(v_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        id<MTLBuffer> buf_z = [ctx->device newBufferWithBytesNoCopy:z_out_ptr
                                                             length:round_up_page(z_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        if (!buf_w || !buf_u || !buf_v || !buf_z) return -1;

        CProjParams pp = { n_u128_col, m_blocks };
        uint32_t n_blocks = k_cols / 4;
        uint32_t num_pairs = (n_blocks * (n_blocks + 1)) / 2;
        uint32_t grid_x = (k_cols <= 64) ? 64 : 16;
        if (v_n_u128 < grid_x * 256) {
            grid_x = (v_n_u128 + 255) / 256;
            if (grid_x == 0) grid_x = 1;
        }
        CGramParams gp = { v_n_u128, k_cols, n_blocks, grid_x };

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:ctx->pso_proj];
        [enc setBuffer:buf_w offset:0 atIndex:0];
        [enc setBuffer:buf_nz1 offset:0 atIndex:1];
        [enc setBuffer:buf_neg1 offset:0 atIndex:2];
        [enc setBuffer:buf_pop offset:0 atIndex:3];
        [enc setBuffer:buf_u offset:0 atIndex:4];
        [enc setBytes:&pp length:sizeof(pp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(m_blocks, k_cols, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:ctx->pso_gram];
        [enc setBuffer:buf_v offset:0 atIndex:0];
        [enc setBuffer:buf_z offset:0 atIndex:1];
        [enc setBytes:&gp length:sizeof(gp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(grid_x, num_pairs, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return ([cmd status] == MTLCommandBufferStatusCompleted) ? 0 : -2;
    }
}

int metal_run_fold_int8(
    void *ctx_ptr,
    void *w_ptr,
    size_t w_bytes_aligned,
    const int8_t *alpha_ptr,
    void *w_out_ptr,
    size_t w_out_bytes_aligned,
    uint32_t m_rows,
    uint32_t n_u32_col,
    uint32_t k_cols,
    uint32_t tau1
) {
    @autoreleasepool {
        MetalCtx *ctx = (MetalCtx *)ctx_ptr;
        id<MTLBuffer> buf_w = [ctx->device newBufferWithBytesNoCopy:w_ptr
                                                             length:round_up_page(w_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        id<MTLBuffer> buf_alpha = [ctx->device newBufferWithBytes:alpha_ptr
                                                           length:(k_cols * tau1)
                                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_out = [ctx->device newBufferWithBytesNoCopy:w_out_ptr
                                                               length:round_up_page(w_out_bytes_aligned)
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];
        if (!buf_w || !buf_alpha || !buf_out) return -1;

        CFoldParams fp = { m_rows, n_u32_col, k_cols, tau1 };
        uint32_t tg = 256;
        uint32_t num_tg = (m_rows + tg - 1) / tg;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_fold];
        [enc setBuffer:buf_w offset:0 atIndex:0];
        [enc setBuffer:buf_alpha offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_tg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return ([cmd status] == MTLCommandBufferStatusCompleted) ? 0 : -2;
    }
}

int metal_run_ntt_commit(
    void *ctx_ptr,
    void *w_ptr,
    size_t w_bytes_aligned,
    void *a_ntt1_ptr,
    void *a_ntt2_ptr,
    size_t a_bytes_aligned,
    const uint32_t *zeta1,
    const uint32_t *zeta1_shoup,
    const uint32_t *zeta2,
    const uint32_t *zeta2_shoup,
    void *partial_c1_ptr,
    void *partial_c2_ptr,
    size_t partial_bytes_aligned,
    uint32_t r_col,
    uint32_t n_u32_col,
    uint32_t k_cols,
    uint32_t num_tiles,
    uint32_t p1,
    uint32_t p2
) {
    @autoreleasepool {
        MetalCtx *ctx = (MetalCtx *)ctx_ptr;
        id<MTLBuffer> buf_w = [ctx->device newBufferWithBytesNoCopy:w_ptr
                                                             length:round_up_page(w_bytes_aligned)
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        id<MTLBuffer> buf_a1 = [ctx->device newBufferWithBytesNoCopy:a_ntt1_ptr
                                                              length:round_up_page(a_bytes_aligned)
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil];
        id<MTLBuffer> buf_a2 = [ctx->device newBufferWithBytesNoCopy:a_ntt2_ptr
                                                              length:round_up_page(a_bytes_aligned)
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil];
        id<MTLBuffer> buf_pc1 = [ctx->device newBufferWithBytesNoCopy:partial_c1_ptr
                                                               length:round_up_page(partial_bytes_aligned)
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];
        id<MTLBuffer> buf_pc2 = [ctx->device newBufferWithBytesNoCopy:partial_c2_ptr
                                                               length:round_up_page(partial_bytes_aligned)
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];
        if (!buf_w || !buf_a1 || !buf_a2 || !buf_pc1 || !buf_pc2) return -1;

        CNttCommitParams np = { r_col, n_u32_col, k_cols, num_tiles, p1, p2 };
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_commit];
        [enc setBuffer:buf_w offset:0 atIndex:0];
        [enc setBuffer:buf_a1 offset:0 atIndex:1];
        [enc setBuffer:buf_a2 offset:0 atIndex:2];
        [enc setBytes:zeta1 length:256 * sizeof(uint32_t) atIndex:3];
        [enc setBytes:zeta1_shoup length:256 * sizeof(uint32_t) atIndex:4];
        [enc setBytes:zeta2 length:256 * sizeof(uint32_t) atIndex:5];
        [enc setBytes:zeta2_shoup length:256 * sizeof(uint32_t) atIndex:6];
        [enc setBuffer:buf_pc1 offset:0 atIndex:7];
        [enc setBuffer:buf_pc2 offset:0 atIndex:8];
        [enc setBytes:&np length:sizeof(np) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, k_cols, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return ([cmd status] == MTLCommandBufferStatusCompleted) ? 0 : -2;
    }
}
