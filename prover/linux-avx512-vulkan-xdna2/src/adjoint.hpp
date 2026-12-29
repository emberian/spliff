#pragma once
#include "ring.hpp"
namespace pcs {
// Apply the transpose of the circuit's linear forms to the random
// gate point and output checks. The verifier reads the packed reverse
// program from the executable, without evaluating any forward gates.
static vector<F> adjoint(const Dag &dag, const Statement &s, const vector<F> &r, int lo, F factor,
#if defined(SPLIFF_Q36) && defined(VERIFIER_ONLY)
                         std::function<void(vector<F> &)> &finish,
#endif
                         const vector<F> &out) {
#ifdef VERIFIER_ONLY
    const u64 *end = public_parameters + 16;
    for (int i = 0; i <= last; i++) {
#ifdef SPLIFF_Q36
        end += keySize(i);
#else
        end += stride(i) * rank;
#endif
    }
    auto base = reinterpret_cast<const u32 *>(end);
    auto code = base + base[s.kind];
    int size = *code++;
    vector<F> a(size);
    auto low = eq(&r[lo], 8), high = eq(&r[lo + 8], s.bits - lo - 8);
    for (auto &v : high)
        v = v * factor;
    par(ceildiv(dag.n, 2048), [&](int tile) {
        for (int i = tile * 2048; i < std::min(dag.n, (tile + 1) * 2048); i++)
            a[code[i]] = low[i % 256] * high[i / 256];
    });
    code += dag.n;
    for (int i = 0; i < s.outputs; ++i) {
        auto &v = a[*code++];
        v = v + out[i];
    }
#ifdef SPLIFF_Q36
    // The reverse pass depends only on the initialized gate weights.
    // Run it alongside the independent projection in the verifier.
    finish = [size, code, &dag](vector<F> &a) mutable {
#endif
        for (int i = size - 1; i >= dag.base; --i) {
            int count = *code++;
            auto v = a[i];
            for (int j = 0; j < count; ++j) {
                u32 e = *code++;
                int scale = i32(e) >> 24;
                auto &x = a[e & 0xffffff];
                F t = scale <= -2 ? v + v : v;
                if (scale == -4)
                    t = t + t;
                x = scale < 0 ? x - t : x + t;
            }
        }
#ifdef SPLIFF_Q36
    };
#endif
#else
    auto low = eq(&r[lo], 8), high = eq(&r[lo + 8], s.bits - lo - 8);
    for (auto &v : high)
        v = v * factor;
    vector<F> a(dag.size());
    par(ceildiv(dag.n, 1024), [&](int tile) {
        for (int i = tile * 1024; i < std::min(dag.n, (tile + 1) * 1024); i++)
            a[dag.v[i]] = low[i % 256] * high[i / 256];
    });
    for (int i = 0; i < s.outputs; ++i)
        a[dag.out[i]] = a[dag.out[i]] + out[i];
    for (int i = int(dag.ops.size()) - 1; i >= 0; --i) {
        auto &o = dag.ops[i];
        for (int j = 0; j < o.count; j++) {
            auto &x = a[o.src[j]];
            x = x + a[dag.base + i].times(o.scale[j]);
        }
    }
#endif
    return a;
}
} // namespace pcs
