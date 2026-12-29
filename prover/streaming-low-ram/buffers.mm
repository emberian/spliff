// Account for live prover arrays by phase, in bytes. No device is created.
// Library workspaces, allocator rounding and stacks are covered separately
// by the actual benchmark high-water marks.
#include "leaf.hpp"

template <class U> size_t bytes(const vector<U> &v) {
    return v.capacity() * sizeof(U);
}

static void layout(const Dimensions &s) {
    const size_t packed = 2 * Tile * K / 8, header = s.header(), tiles = packed + header;
    const size_t state = K * s.words *
                         (s.sim           ? sizeof(Trace::SimonState)
                          : s.words == 16 ? sizeof(Working)
                                          : sizeof(Cursor));
    const size_t key = sizeof(Shoup) * 512 + sizeof(u32) * (16 * Tile + 2 * 32 * 1024);
    const size_t commit = tiles + state + key;
    const size_t project = tiles + sizeof(u32) * (K * 256 + K) + sizeof(i64) * K * K +
                           sizeof(float) * (K * Terms + Project::panel * (K + Terms));
    const size_t fold = packed + K * T + sizeof(u32) * 32 * 256 * 9 + RowBytes * Tile;
    Program p(s.sim);
    const size_t program = bytes(p.ops) + bytes(p.gates) + bytes(p.input) + bytes(p.output);
    const size_t registers = size_t(p.slots) * Affine::line * sizeof(i16);
    const int k = s.m / 64 > 110592 ? 8 : 6;
    const size_t table = (s.m >> k) * sizeof(Pair), pending = k == 8 ? 3 * s.n * sizeof(Pair) : 0;
    const size_t io = s.sim ? s.inputs * (Slice * RowBytes + K * sizeof(u64)) : 0;
    const size_t leaf =
        fold + program + registers + io + table + pending + sizeof(TwoRounds) * (Tile / 256);
    Dag d(s.sim);
    circuit(d, s.sim);
    const size_t dag = bytes(d.ops) + bytes(d.out) + bytes(d.v);
    const size_t tie =
        fold + dag +
        sizeof(F) * (d.size() + s.lanes + (1 << (s.bits - std::countr_zero(unsigned(s.lanes)))) + s.n +
                     s.inputs);
    // Include all construction-time register bookkeeping with room for
    // vector growth. These temporaries die before allocating the registers.
    const size_t construction = fold + dag + program + 4 * sizeof(int) * d.size();
    const size_t max = std::max({commit, project, leaf, tie, construction});
    printf("%s %d slots=%d registers=%zu program=%zu table=%zu pending=%zu commit=%zu project=%zu "
           "leaf=%zu tie=%zu compile=%zu compact_arrays=%zu\n",
           s.name(), s.count(), p.slots, registers, program, table, pending, commit, project, leaf, tie,
           construction, max);
    CHECK(state <= 12 * MiB && max < 24 * MiB && table + pending < 12 * MiB);
}
int main() {
    layout(Dimensions(false, 16384));
    layout(Dimensions(true, 65536));
    layout(Dimensions(false, 65536));
    layout(Dimensions(false, 262144));
}
