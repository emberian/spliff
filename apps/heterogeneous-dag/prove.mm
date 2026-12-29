#include "run.hpp"
using namespace dag;

// One u64 per input bit plane. Only public source outputs cross a route.
static vector<WitnessInputs> fixture(Graph &g) {
    vector<WitnessInputs> secrets(g.nodes.size());
    for (size_t v = 0; v < g.nodes.size(); ++v) {
        auto &node = g.nodes[v];
        Node id = Node(v + (g.wide ? 0 : int(Fee)));
        auto &c = node.cone;
        auto &priv = secrets[v].priv_in;
        priv.resize(node.stmt.shape.priv_in_u64_count());
        vector<u64> x(c.inputs), scratch;
        for (int col = 0; col < K; ++col) {
            arc4random_buf(x.data(), x.size() * sizeof(u64));
            for (auto r : g.routes) if (r.dst == id) {
                auto &src = g[r.src];
                auto stride = src.cone.pub_in_bits + src.cone.outputs;
                std::copy_n(src.stmt.pub.data() + col * stride + src.cone.pub_in_bits, r.width,
                            x.data() + r.offset);
            }
            if (id == Alu) std::fill_n(x.data() + 128, 8, 0); // ADD64
            if (id == Shift) {
                std::fill_n(x.data() + 64, 9, 0);
                x[64] = x[70] = ~0ULL; // shift left by one
            }
            if (id == Fee) {
                // before = 2 * fee, after = fee.
                x[0] = 0;
                std::copy_n(x.data() + 1, 63, x.data() + 64);
                x[127] = 0;
                std::copy_n(x.data() + 64, 64, x.data() + 128);
                x[193] = x[194] = ~0ULL;
                x[195] = 0;
            }
            if (id == Vote) x[63] = x[127] = 0; // no stake overflow
            if (id == Canon) std::fill_n(x.data() + 380, 4, 0); // R < 2^380
            auto p = node.stmt.pub.data() + col * (c.pub_in_bits + c.outputs);
            std::copy_n(x.data(), c.pub_in_bits, p);
            if (!priv.empty())
                std::copy(x.begin() + c.pub_in_bits, x.end(),
                          priv.begin() + col * (c.inputs - c.pub_in_bits));
            c.eval_64lanes(x.data(), 1, nullptr, nullptr, 0, p + c.pub_in_bits, scratch);
            if (id == Fee || id == Vote || id == Canon)
                require(p[c.pub_in_bits + c.outputs - 1] == ~0ULL, "fixture predicate");
        }
    }
    return secrets;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        return run([&] {
            require(argc == 2 || (argc == 3 && string(argv[2]) == "wide"), "usage: prove PREFIX [wide]");
            Graph g(argc == 3);
            auto secrets = fixture(g);
            auto proof = spliff::prove_dag_zk(g.nodes, secrets, g.edges, init_backend(argv[0]));
            save(argv[1], g.encode(), proof);
        });
    }
}
