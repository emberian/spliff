#pragma once
// Only the block equation addresses the ordered image prefix. Its
// coefficient at (b,k,i) is -block[b] * right[k,i]. The prefix root
// opens on the next vector, so it needs no second product here.
namespace pages {
constexpr int size = H, per_image = 10;
ENTRY fold_images(const int *x, const F *block, const F *right, Pair *terms, int blocks) {
    int i = IDX;
    Dot acc{};
    for (int j = 0; j < blocks; ++j)
        acc.mac(block[j], x[j * per_image * size + i]);
    terms[i] = {F{} - right[i], acc.sum()};
}

// d and h are laid out as two sets of ordered 20-rank blocks.
// For each plane fold all blocks into a single representative. The
// largest partial limb is below 1024 * 32768 * 2^32.
constexpr int ranks = 20, slice = 128;
ENTRY fold_aux(const int *x, const F *weights, const F *row, Pair *out, int blocks) {
    int i = IDX, plane = i / (ranks * slice);
    int pos = plane * blocks * ranks * slice + i % (ranks * slice);
    Dot sum{};
    for (int b = 0; b < blocks; ++b)
        sum.mac(weights[b], x[pos + b * ranks * slice]);
    out[i] = {row[i], sum.sum()};
}
// All 128 coefficients for one rank now have a single evaluation.
// Restore the weight for every original rank, preserving its witness
// evaluation and the exact order of the subsequent full rotation fold.
ENTRY restore_aux(Pair *dst, const Pair *row, const F *weights, int blocks) {
    int i = IDX;
    if (i < 2 * ranks * blocks) {
        int group = i / ranks;
        dst[i].x = row[(group / blocks) * ranks + i % ranks].x * weights[group % blocks];
    }
}

// Before the first between-page round, recover both original factors
// at the within-page challenge. Every page keeps its own witness value.
ENTRY evaluate_pages(const int *x, const F *within, const F *block, const Pair *terms,
                     Pair *out) {
    int j = blockIdx.x, k = j % per_image;
    Dot acc{};
    for (int i = threadIdx.x; i < size; i += 256)
        acc.mac(within[i], x[j * size + i]);
    F a = warpSum(acc.sum());
    __shared__ F partial[8];
    if (!(threadIdx.x % 32))
        partial[threadIdx.x / 32] = a;
    __syncthreads();
    if (!threadIdx.x) {
        F q = terms[k].x * block[j / per_image];
        F v{};
        for (int i = 0; i < 8; ++i)
            v = v + partial[i];
        out[j] = {q, v};
    }
}
} // namespace pages

// One column challenge acts on all 64 rotations. Materialize its
// 64-by-64 signed byte matrix in m16n8k32 B-fragment order.
namespace short_fold {
ENTRY pack_rotations(const int *c, uint2 *out) {
    int lane = IDX % 32, col = IDX / 512;
    int k = IDX / 32 % 8 * 8 + lane / 4;
    int first = IDX / 256 % 2 * 32 + lane % 4 * 4;
    W words[2]{};
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int h = first + 16 * i + j;
            int v = c[col * 64 + ((k - h) & 63)];
            words[i] |= W((h > k ? -v : v) & 255) << (8 * j);
        }
    out[IDX] = make_uint2(words[0], words[1]);
}

FN void product(int *c, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// A warp multiplies sixteen complete rings by the same quinary
// challenge. Signed byte planes sum exactly before recombination.
// Adding 128 in the low two bytes propagates both carries into byte 2.
FN uint4 balanced(uint4 x) {
    auto digit = [](W v) { return (v + 0x8080u) ^ 0x8080u; };
    return make_uint4(digit(x.x), digit(x.y), digit(x.z), digit(x.w));
}
ENTRY fold_columns(const uint4 *x, const uint2 *rotations, S *partial, int rows, int cols) {
    int lane = threadIdx.x % 32, g = lane / 4;
    int row = (IDX / 32) * 16 + g;
    int part = blockIdx.y;
    int acc[8][3][4]{};
    for (int j = part * 64; j < min(cols, (part + 1) * 64); ++j) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            auto p = x + (j * rows + row * 64) / 4 + half * 8 + lane % 4;
            auto a = balanced(p[0]), b = balanced(p[128]);
            auto c = balanced(p[4]), d = balanced(p[132]);
#pragma unroll
            for (int digit = 0; digit < 3; ++digit) {
                auto frag = b4tile::transpose(a, b, c, d, digit);
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    product(acc[k][digit], frag, rotations[((j * 2 + half) * 8 + k) * 32 + lane]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int dst = (row + 8 * (i / 2)) * 64 + k * 8 + lane % 4 * 2 + i % 2;
            partial[part * rows + dst] = S(acc[k][0][i]) + 256 * S(acc[k][1][i]) + 65536 * S(acc[k][2][i]);
        }
}
ENTRY fold_digits(const S *partial, int *out, int rows, int parts, int planes) {
    S z = 0;
    for (int i = 0; i < parts; ++i)
        z += partial[i * rows + IDX];
    for (int i = 0; i < planes; ++i) {
        int v = int((z + 32768) & 65535) - 32768;
        out[(IDX & ~63) * planes + IDX % 64 + i * 64] = v;
        z = (z - v) >> 16;
    }
}
} // namespace short_fold

// Q = B^2 - 303. Subtract Q * floor(hi/B) before recombining the
// halves. The remainder fits a signed 64-bit word even for the largest
// pair of centered p61 inputs. Division must be exact.
ENTRY lift_planes(const U *a, const U *c, int *out, W *bad, int n) {
    if (IDX >= n)
        return;
    constexpr S B = 1 << 18, modulus = B * B - 303;
    int j = IDX / 64 * 128 + IDX % 64;
    auto center = [](U x) { return S(x) - (x > P / 2 ? S(P) : 0); };
    S lo = center(a[j]) - center(c[j]);
    S hi = center(a[j + 64]) - center(c[j + 64]);
    S top = hi >> 18;
    S remainder = lo + B * (hi - B * top) + 303 * top;
    S correction = remainder / modulus;
    if (correction * modulus != remainder)
        atomicOr(bad, 1u);
    S d = top + correction;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        S v = k == 0 ? d : B * d - hi;
        int low = int((v + 32768) & 65535) - 32768;
        S high = (v - low) >> 16;
        if (high < -32768 || high > 32767)
            atomicOr(bad, 2u);
        out[k * 2 * n + j] = low;
        out[k * 2 * n + j + 64] = int(high);
    }
}
