#include "run.hpp"
using namespace dag;

int main(int argc, char **argv) {
    spliff::g_max_threads = 1;
    return run([&] {
        require(argc == 3 || (argc == 4 && string(argv[3]) == "controls"),
                "usage: verify PUBLIC PROOF [controls]");
        Files f(argv[1], argv[2]);
        auto g = Graph::decode(f.pub);
        HeterogeneousDagVerifier ws(K);
        auto verify = [&] { return ws.verify(g.nodes, g.edges, f.proof); };
        check(verify());
        if (argc == 4) {
            controls(f.proof, verify);
            g[Vote].stmt.pub[0] ^= 1;
            auto error = verify();
            require(error && string(error) == "dag_edge_io_tie_mismatch", "edge control");
            g[Vote].stmt.pub[0] ^= 1;
            g[Canon].stmt.pub.back() ^= 1;
            require(verify() != nullptr, "terminal output control");
        }
        std::printf("ACCEPT nodes=%zu ties=%zu\n", g.nodes.size(), g.edges.size());
    });
}
