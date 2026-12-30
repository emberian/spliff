"""Replace the fixed public hash endpoint with the signature transpose."""
def adapt(out, edit, section):
    p = out/"bridge.hpp"
    s = edit(p.read_text(), '#include "adjoint.hpp"', '#include "pullback.hpp"')
    s = s.replace("const Dag &dag", "const pq::Program &dag")
    s = section(s, "    // Public-input/output evaluation", "    // Pull the Bin1", "")
    s = section(s, "        int lo = lg(s.lanes);", "        col.resize(cols);", """
        require(!fast, "PQ requires SPLIFF");
        // Link projections were committed before alpha. Each adjacent pair
        // gets opposite weights on its outgoing and incoming blocks.
        auto link = randoms(sm, K), linkRow = randoms(sm, R);
""")
    s = section(s, "#if defined(SPLIFF_Q36) && defined(VERIFIER_ONLY)\n        // The public I/O",
                "        // Sumcheck over the ring index", """
        pq::Pullback a(dag, s, r, factor, out, original);
        rhs = rhs - a.known + maskWt * sc.prefix + targetWt * sc.initial;
        auto gpu = outer.engine.device;
        LinearTable pairs(0, H / D, false);
        if (gpu) gpu->bridge(wj, block, a.calls, a.gate.data(), col, a.route);
        else require(!tape.prove, "CUDA device required");
""")
    s = section(s, "            // Pull the inner row point", "            evals = std::move(w);", """
#ifdef VERIFIER_ONLY
#ifdef __AVX2__
            Eval pulled = projectAVX(proj, wj, lin.point, [] {});
#else
            Eval pulled = projectAt(proj, wj, [] {}, lin.point);
#endif
            par(B, [&](int j) {
                for (int k = 0; k < D; ++k) w[j][k] = block[j] * pulled[k];
                a.block(j, er, w[j]);
            });
#endif
""")
    s = section(s, "#if defined(__AVX512F__) && defined(__AVX512IFMA__)\n        // Packed FastBool",
                "        outer.firstFold", "        auto &read = get;\n#ifdef SPLIFF_Q36\n")
    s = edit(s, "                F total = F{} - yr * yt;", """
                F edge{};
                int stride = K / dag.l.segments;
                for (int i = 0; i < K - stride; ++i)
                    edge = edge + link[i] * (tile.high(aux, i*B+1) - tile.high(aux,(i+stride)*B));
                F total = edge * dot(tile.lo.data(), linkRow.data(), R) - yr * yt;""")
    s = edit(s, "            int off = wt.size();", """
            for (F a : link) wt.push_back(beta * a);
            wt.insert(wt.end(), linkRow.begin(), linkRow.end());
            int off = wt.size();""")
    p.write_text(s)
    p = out/"q36/ring.hpp"
    p.write_text(edit(p.read_text(), "const F *gate, const vector<F> &col, bool fast)",
                      "const F *gate, const vector<F> &col, const vector<F> &router)"))
    p = out/"q36/cascade.hpp"
    # At this size the first Q36 layer needs 30 Boolean coordinates.
    p.write_text(edit(p.read_text(), "bankSize = 2 * 29 + 1", "bankSize = 2 * 31 + 1"))
