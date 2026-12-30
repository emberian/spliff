#include "run.hpp"
#ifdef __linux__
#include "../semvm-contracts/cpu.hpp"
#endif
using namespace dag;

// One u64 per input bit plane. Only public source outputs cross a route.
static vector<WitnessInputs> fixture(Graph &g) {
    vector<WitnessInputs> secrets(g.nodes.size());
    for (size_t v = 0; v < g.nodes.size(); ++v)
        secrets[v].priv_in.resize(g.nodes[v].stmt.shape.priv_in_u64_count());

    // Routes never cross columns. Traverse each column in topological
    // order on one worker and reuse its wire scratch across all nodes.
    int workers = std::min(K, g_max_threads);
    array<u64, K> valid;
    valid.fill(~0ULL);
    par_for(workers, [&](int worker) {
        vector<u64> inputs, scratch;
        for (int col = worker; col < K; col += workers) {
            for (size_t v = 0; v < g.nodes.size(); ++v) {
                auto &node = g.nodes[v];
                Node id = Node(v + (g.wide ? 0 : int(Fee)));
                const auto &c = node.cone;
                auto p = node.stmt.pub.data() + col * (c.pub_in_bits + c.outputs);
                auto &priv = secrets[v].priv_in;
                auto secret = priv.empty() ? nullptr : priv.data() + col * (c.inputs - c.pub_in_bits);
                // Only split inputs need a contiguous temporary for eval_64lanes.
                if (secret && c.pub_in_bits) inputs.resize(c.inputs);
                auto x = !secret ? p : c.pub_in_bits ? inputs.data() : secret;
                if (secret)
                    arc4random_buf(x + c.pub_in_bits, (c.inputs - c.pub_in_bits) * sizeof(u64));
                for (auto r : g.routes) if (r.dst == id) {
                    auto &src = g[r.src];
                    auto stride = src.cone.pub_in_bits + src.cone.outputs;
                    std::copy_n(src.stmt.pub.data() + col * stride + src.cone.pub_in_bits, r.width,
                                x + r.offset);
                }
                if (id == Alu) std::fill_n(x + 128, 8, 0); // ADD64
                if (id == Shift) {
                    std::fill_n(x + 64, 9, 0);
                    x[64] = x[70] = ~0ULL; // shift left by one
                }
                if (id == Fee) {
                    // before = 2 * fee, after = fee.
                    x[0] = 0;
                    std::copy_n(x + 1, 63, x + 64);
                    x[127] = 0;
                    std::copy_n(x + 64, 64, x + 128);
                    x[193] = x[194] = ~0ULL;
                    x[195] = 0;
                }
                if (id == Vote) x[63] = x[127] = 0; // no stake overflow
                if (id == Canon) std::fill_n(x + 380, 4, 0); // R < 2^380
                if (secret && c.pub_in_bits) {
                    std::copy_n(x, c.pub_in_bits, p);
                    std::copy(x + c.pub_in_bits, x + c.inputs, secret);
                }
                c.eval_64lanes(x, 1, nullptr, nullptr, 0, p + c.pub_in_bits, scratch);
                if (id == Fee || id == Vote || id == Canon)
                    valid[col] &= p[c.pub_in_bits + c.outputs - 1];
            }
        }
    });
    for (auto mask : valid) require(mask == ~0ULL, "fixture predicate");
    return secrets;
}

int main(int argc, char **argv) {
#ifdef SPLIFF_ENABLE_METAL
    @autoreleasepool
#endif
    {
        return run([&] {
            string mode = argc == 3 ? argv[2] : "";
            require(argc == 2 || (argc == 3 && (mode == "wide" || mode == "both")),
                    "usage: prove PREFIX [wide|both]");
            HeterogeneousDagProver ws(K, init_backend(argv[0]));
            auto prove = [&](bool wide, const string &prefix) {
                Graph g(wide);
                auto secrets = fixture(g);
                auto proof = ws.prove(g.nodes, secrets, g.edges, os_urandom_32());
                save(prefix, g.encode(proof.cone_sha256), proof);
            };
            if (mode == "both") {
                prove(false, string(argv[1]) + ".small");
                prove(true, string(argv[1]) + ".wide");
            } else {
                prove(mode == "wide", argv[1]);
            }
        });
    }
}
