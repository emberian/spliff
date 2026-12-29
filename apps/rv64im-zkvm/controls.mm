#include "receipt.hpp"
#include "leaf.hpp"
#include <random>

// Scalar integer interpretation of just the decoder cone, independent
// of bit packing, instruction fetch, bus balancing and the leaf proof.
struct DecodeCheck {
    Circuit c;
    Registers regs;
    vector<int> wire;
    DecodeCheck() {
        Word bits = c.input(INSN, 32), selectors = c.input(OPS, MUL + 1);
        Word m = c.input(MOP, INVALID - MUL), imm = c.input(IMM);
        Word x = c.input(X), y = c.input(Y);
        regs = makeI(c, bits, selectors, m, imm, x, y);
        wire.resize(c.nodes.size());
        wire[1] = 1;
    }
    bool accepts(u32 insn, Dec d, u64 x = 0, u64 y = 0) {
        Inputs row{};
        row[INSN] = insn;
        row[OPS] = 1ull << (d.mul() ? MUL : d.op);
        row[MOP] = 1ull << (d.mul() ? d.op - MUL : 0);
        row[IMM] = d.imm;
        row[X] = x;
        row[Y] = y;
        for (size_t j = 2; j < wire.size(); ++j) {
            auto n = c.nodes[j];
            switch (n.op) {
            case Circuit::Raw:
                wire[j] = (row[n.x] >> n.y) & 1;
                break;
            case Circuit::Carry:
                wire[j] = (wire[n.x] + wire[n.y] + wire[n.z]) / 2;
                break;
            case Circuit::Copy:
                wire[j] = wire[n.x];
                break;
            case Circuit::Plus:
                wire[j] = wire[n.x] + wire[n.y];
                break;
            case Circuit::Minus:
                wire[j] = wire[n.x] - wire[n.y];
                break;
            }
        }
        for (int id : c.cone)
            if (wire[id] != 0 && wire[id] != 1)
                return false;
        auto reg = [&](const Word &w) {
            u32 v = 0;
            for (int j = 4; j >= 0; --j)
                v = v * 2 + wire[w[j]];
            return v;
        };
        return reg(regs.rs1) == d.rs1 && reg(regs.rs2) == d.rs2 && reg(regs.rd) == d.rd;
    }
};
static void decoder() {
    DecodeCheck ck;
    array<bool, INVALID> seen{};
    auto test = [&](u32 w) {
        Dec d;
        try {
            d = decode(w);
        } catch (const std::runtime_error &) {
            return;
        }
        if (!seen[d.op]) {
            for (int id = 0; id < INVALID; ++id) {
                Dec other = d;
                other.op = Op(id);
                CHECK(ck.accepts(w, other) == (id == d.op));
            }
            seen[d.op] = true;
        }
        CHECK(ck.accepts(w, d));
        d.imm ^= 1ull << (w % 64);
        CHECK(!ck.accepts(w, d));
    };
    std::mt19937 gen(77);
    for (u32 opcode : {3, 15, 19, 23, 27, 35, 51, 55, 59, 99, 103, 111})
        for (u32 f = 0; f < 8; ++f)
            for (u32 g = 0; g < 128; ++g)
                test(opcode | (f << 12) | (g << 25) | (gen() & 0x1ff8f80));
    test(0x73);
    test(0x100073);
    CHECK(std::all_of(seen.begin(), seen.end(), [](bool x) { return x; }));
    for (u32 w : {0x0200101b, 0x04001013, 0x200073, 0x707b, 0x300f, 0x2063, 0x7003, 0x4023}) {
        for (int id = 0; id < INVALID; ++id)
            CHECK(!ck.accepts(w, Dec{Op(id)}));
    }
    for (u32 w : {0x37, 0x17, 0x6f})
        CHECK(ck.accepts(w, decode(w), ~0ull, ~0ull));
    CHECK(ck.accepts(0x13, decode(0x13), 0, ~0ull));
    CHECK(!ck.accepts(0x13, decode(0x13), 1, 0));
    CHECK(!ck.accepts(0x33, decode(0x33), 0, 1));
    puts("PASS every RV64IM selector, immediate mutation, reserved encodings and format-gated x0");
}
static void rangeChecks() {
    for (i128 x : {std::numeric_limits<i128>::min(), std::numeric_limits<i128>::max(),
                   i128(-1), -i128(q61), i128(0), i128(q61) * q61 + 1})
        CHECK(fromSigned(x) == (x % q61 + q61) % q61);
    vector<i16> z(H * T);
    vector<i32> y(K * R);
    vector<u32> c(K * CW);
    auto valid = [&] { return validBlocks(H, H - 1, c.data(), y.data(), z.data()); };
    z[0] = 32512;
    CHECK(valid());
    for (int v : {32513, -32513, -32768}) {
        z[0] = v;
        CHECK(!valid());
    }
    z[0] = 0;
    z.back() = 1;
    CHECK(!valid());
    z.back() = 0;
    y[0] = 36 * 256 + 1;
    CHECK(!valid());
    y[0] = 0;
    c.back() = P[1];
    CHECK(!valid());
    Alpha alpha{};
    Claim target(vector<u32>(K * K).data(), alpha, 1);
    Mix mix(Hash("linear-check"));
    E before = mix.start(target);
    target.lin[0] = 1;
    CHECK(mix.start(target) != before);
    Image im(vector<u8>{0x13,0,0,0});
    State st{};
    st.count=1;
    st.pc=base+4;
    Layout layout(im,st);
    layout.runs={{0,1,K}};
    layout.validate();
    execution::Plan plan(layout);
    auto hash=plan.digest();
    auto &table=plan.tables.front();
    auto &node=table.c.nodes.at(2);
    node.x^=1;
    CHECK(hash!=plan.digest());
    node.x^=1;
    CHECK(hash==plan.digest());
    table.ports.front().sign*=-1;
    CHECK(hash!=plan.digest());
    puts("PASS signed 128-bit endpoints, norm, padding, V6 claim and DAG edge binding");
}
static void sharedBlocks() {
    Hash seed("shared-block-test");
    // The app generator takes the floor and the shared table rounds to
    // nearest. Check the full tail as well as samples near the mode.
    static_assert(std::size(spliff::CDT_CUTS) == std::size(cdtCuts));
    spliff::CdtGaussianSampler sampler(seed.digest());
    for (size_t i = 0; i < std::size(cdtCuts); ++i) {
        auto cut = spliff::CDT_CUTS[i].cut;
        CHECK(cut == cdtCuts[i] || cut == cdtCuts[i] + 1);
        for (u128 x : {cut - 1, cut}) {
            for (int sign : {0, 1}) {
                sampler.rem_signs = 1;
                sampler.signs = sign;
                sampler.pos = 0;
                memcpy(sampler.buf, &x, sizeof(x));
                i64 mag = i + (x == cut);
                CHECK(sampler.sample_base_sigma8() == (sign ? -mag : mag));
            }
        }
    }
    array<u128, CW> u;
    array<u8, CW / 8> signs;
    array<i8, CW> noise;
    seed.get(u.data(), sizeof(u));
    seed.get(signs.data(), sizeof(signs), sizeof(u));
    Blind::sample(seed, noise.data());
    for (int i = 0; i < CW; ++i) {
        int mag = std::upper_bound(std::begin(cdtCuts), std::end(cdtCuts), u[i]) - cdtCuts;
        CHECK(noise[i] == (signs[i / 8] >> (i % 8) & 1 ? -mag : mag));
    }
    Projection j(H);
    j.expand(seed);
    Alpha a{};
    vector<i16> z(H * T);
    vector<i32> y(K * R);
    for (int t = 0; t < T; ++t)
        a[t] = t % 2 ? -1 : 1;
    std::mt19937 gen(89);
    for (int i = 0; i < H; ++i) {
        int v = i < 2 ? (i ? -32512 : 32512) : int(gen() % 65025) - 32512;
        for (int t = 0; t < T; ++t)
            z[i * T + t] = a[t] * v;
    }
    for (int row = 0; row < R; ++row) {
        i64 dot = 0;
        auto bits = j.j.raw.p + row * (H / 16);
        for (int i = 0; i < H; ++i) {
            auto bit = [&](int k) { return int(bits[k / 32] >> (k % 32) & 1); };
            dot += (bit(i) - bit(i + H)) * z[i * T];
        }
        y[row] = dot;
    }
    CHECK(j.check(y.data(), z.data(), a.data()));
    y[R - 1]++;
    CHECK(!j.check(y.data(), z.data(), a.data()));
    puts("PASS 128-bit CDT and signed Bin1 against scalar integer references");
}
static void sharedBlinding() {
    // A constant -1 has residue p-1 at every frequency. Its product
    // with another -1 must contribute exactly one, even at rank eight.
    for (int rank : {7, 8}) {
        spliff::SharedBlockB4Key key(rank);
        int n = rank * 256;
        int rings=key.blind_rings;
        vector<i32> r(256*rings), z(H);
        vector<i64> rf(256*rings);
        vector<u32> c(2 * n), folded(2 * n);
        for (int i = 0; i < 2; ++i)
            std::fill_n(key.blind_freq.data() + i * rings * n, rings * n, P[i] - 1);
        for (int i = 0; i < rings; ++i)
            r[256 * i] = rf[256 * i] = -1;
        key.add_mlwe_blinding(r.data(), c.data());
        key.commit_signed_block_with_blind(z.data(), 1, rf.data(), folded.data());
        CHECK(c == folded);
        CHECK(std::all_of(c.begin(), c.end(), [rings](u32 x) { return x == u32(rings); }));
    }
    puts("PASS shared rank-7 and rank-8 blinding accumulators at both CRT boundaries");
}
int main() {
    decoder();
    rangeChecks();
    sharedBlocks();
    sharedBlinding();
}
