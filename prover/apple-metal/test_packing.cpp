// Both Apple drivers use this generator. Repartition the same seeded
// records into one or four words per column and compare every plane.
#include <spliff/cone.hpp>
#include <cstdio>

using namespace spliff;

static void compare_planes(const vector<u64> &wide, const vector<u64> &flat, int slabs) {
    SPLIFF_CHECK(wide.size() == flat.size() && flat.size() % slabs == 0);
    size_t bits = flat.size() / slabs;
    for (int i = 0; i < slabs; ++i)
        for (size_t j = 0; j < bits; ++j)
            SPLIFF_CHECK(flat[i * bits + j] == wide[((i / 4) * bits + j) * 4 + i % 4]);
}

int main() {
    for (auto key : {"sha256", "simon128", "rv64im"}) {
        auto cone = ConeDesc::load(string("../cones/") + key + ".cone");
        for (int instances : {16384, 65536}) {
            int k = instances / 64;
            PublicStatement wide, flat;
            WitnessInputs w, f;
            generate_instance_and_witness(cone, k / 4, instances, 1234, wide, w);
            generate_instance_and_witness(cone, k, instances, 1234, flat, f);
            SPLIFF_CHECK(wide.shape.words == 4 && flat.shape.words == 1);
            compare_planes(wide.pub, flat.pub, k);
            compare_planes(w.priv_in, f.priv_in, k);
            std::printf("PASS %s %d instances K=%d and K=%d identical planes\n", key, instances, k / 4, k);
        }
    }
}
