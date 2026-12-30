#pragma once
// The terminal grid is append-only. Commit each prefix before the next
// dependent challenge. The R36 opening binds all prefixes to the final
// p61 equation, including the masks and the last folded column.
#include "compact36.hpp"
namespace paired::tucked {
inline thread_local int attempts = 0;
struct Opening {
    compact36::Opening proof;
    size_t bound = 0;
    void parameters(Transcript &tr) {
#ifdef RV_DISCRETE
        if (::gpu) {
            static compact36::Device dev(::module, ::gpuMS);
        }
#endif
        tr.h.put("rv64/r36/v10");
        tr.h.put(compact36::Q36);
        tr.h.put(compact36::Root);
        tr.h.put(compact36::Blind);
        tr.h.put(compact36::LeafRank);
    }
    void seal(Wire &w, Transcript &tr, auto &g, size_t start, bool last) {
        require(start == bound && g.n > start && !(g.n % D) && g.n <= 512 * 1024, "R36 prefix");
        Span lap("tucked.publish");
        bound = g.n;
        tr.h.put(start);
        tr.h.put(bound);
        tr.h.put(last);
        if (!start && w.prove)
            proof.coins.seed.put(os_urandom_32());
        int n = int(bound - start);
        vector<i16> v;
        u64 grid = 0;
        if (w.prove) {
#ifdef RV_DISCRETE
            if (::gpu) {
                // The grid and cap use stream zero. Check the sticky replay
                // and digit overflow flag before absorbing the root.
                auto buf = g.data.buffer(bound);
                ::Batch b;
                b.prefix();
                grid = buf->device + start * sizeof(i16);
            } else
#endif
            {
                v.resize(n);
                g.data.io(false, start, v.data(), n);
            }
        }
        array<u8, compact36::Opening::rootBytes> bytes{};
        w.flush();
        if (!w.prove)
            w.data(bytes.data(), bytes.size());
        proof.append(w.prove, v.data(), n, int(start), 3, bytes.data(), grid);
        if (w.prove)
            w.data(bytes.data(), bytes.size());
        tr.h.put(bytes);
    }
    void finish(Wire &w, Transcript &tr, const Equations &equations) {
        Span::mark("tucked.bound", bound);
        Span::mark("tucked.roots", proof.list.size());
        Span::mark("wire.cap", w.pos);
        System eq(tr);
        equations(eq);
        Weights q(bound);
        par_for(ceildiv(bound, 4096), [&](int j) {
            size_t off = size_t(j) * 4096;
            eq.fill(off, span(q).subspan(off, std::min<size_t>(bound - off, 4096)));
        });
        Span lap("tucked.open");
        attempts = proof.finish(w.prove, tr.h.digest(), q, eq.rhs, w.buf, w.pos);
    }
};
} // namespace paired::tucked
