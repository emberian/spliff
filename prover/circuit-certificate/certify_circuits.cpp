// Build with certify_circuits.py. The generated include holds verbatim slices of
// the production headers in separate namespaces. No platform SDK needed.
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define CHECK(test) do { if (!(test)) { \
    std::cerr << __FILE__ << ':' << __LINE__ << " failed " #test "\n"; std::exit(1); \
} } while (false)
#include "emitters.hpp"

using std::vector;

// The ordinary Dag discards the public index of a committed input and of
// every output. Observe a second instantiation, checking both its I/O and
// equality with the ordinary instantiation. The verifier ties by position.
template<class D> struct Observe : D {
    using D::D;
    vector<int> seen;
    int input(int j, bool commit) {
        CHECK(j >= 0 && j < this->inputs && !seen[j]++);
        CHECK(commit == !this->sim);
        int x = D::input(j, commit);
        CHECK(x == (commit ? this->wbase : 2) + j);
        return x;
    }
    void output(int x, int j) {
        CHECK(j == this->inputs + int(this->out.size()));
        D::output(x, j);
    }
};

// Lossless row program for byte comparisons. Lanes are a replication factor.
template<class D> std::string program(const D &d) {
    CHECK(d.idx == d.n && int(d.v.size()) == d.n && int(d.out.size()) == d.outputs);
    CHECK(d.wbase == 2 + d.inputs && d.base == d.wbase + d.n);
    std::ostringstream s;
    s << d.n << ' ' << d.inputs << ' ' << d.outputs << ' ' << d.wbase << ' '
      << d.base << ' ' << d.ops.size() << ' ' << (d.sim ? 0 : d.inputs) << '\n';
    for (const auto *ids : {&d.v, &d.out}) {
        for (int x : *ids) {
            CHECK(x >= 0 && x < d.size());
            s << x << ' ';
        }
        s << '\n';
    }
    int next = d.base;
    for (const auto &op : d.ops) {
        CHECK(op.count >= 1 && op.count <= 9);
        for (int j = 0; j < op.count; ++j) {
            CHECK(op.src[j] > 0 && op.src[j] < next);
            s << op.src[j] << ' ' << op.scale[j] << ' ';
        }
        s << '\n';
        ++next;
    }
    CHECK(next == d.size());
    return s.str();
}

using Int = __int128_t;
using UInt = __uint128_t;
using Form = vector<Int>;

// Expand exactly in the original basis [unused, 1, P..., W...].
// Keep only live intermediate forms, including those referenced by output ties.
template<class D> class Expand {
    const D &d;
    vector<int> refs;
    vector<std::unique_ptr<Form>> live;

    void add(Form &dst, int id, int scale) {
        if (id < d.base) {
            if (int(dst.size()) <= id) dst.resize(id + 1);
            CHECK(!__builtin_add_overflow(dst[id], Int(scale), &dst[id]));
            return;
        }
        auto &p = live[id];
        if (!p) {
            p = std::make_unique<Form>();
            const auto &op = d.ops[id - d.base];
            for (int j = 0; j < op.count; ++j)
                add(*p, op.src[j], op.scale[j]);
        }
        CHECK(scale == 1 || scale == -1);
        if (dst.size() < p->size()) dst.resize(p->size());
        for (size_t i = 1; i < p->size(); ++i) {
            if (scale == 1) {
                CHECK(!__builtin_add_overflow(dst[i], (*p)[i], &dst[i]));
            } else {
                CHECK(!__builtin_sub_overflow(dst[i], (*p)[i], &dst[i]));
            }
        }
        CHECK(refs[id] > 0);
        if (--refs[id] == 0) p.reset();
    }

    // CW1: u16 little-endian column, ZigZag unsigned LEB128 coefficient,
    // u16 zero ends a row. A tie has an extra u16 public bit index first.
    vector<unsigned char> buf;
    void u16(int x) {
        CHECK(x >= 0 && x < 65536);
        buf.push_back(x & 255);
        buf.push_back(x >> 8);
    }
    void write() {
        std::cout.write(reinterpret_cast<const char *>(buf.data()), buf.size());
        buf.clear();
    }
    uint64_t l = 0, b = 0, c = 0, ties = 0, pos = 0, neg2 = 0, neg4 = 0;
    UInt largest = 0;
    // One independent Python known-answer trace. Check exact dot products
    // of the expanded rows, including the constant and both kinds of ties.
    std::string basis, cone, public_bits;
    void row(int id, int index, bool tie) {
        Form a;
        add(a, id, 1);
        Int value = 0;
        if (tie) u16(index);
        else {
            int pivot = d.wbase + index;
            CHECK(int(a.size()) > pivot);
            if (a[pivot] == 1) ++pos;
            else if (a[pivot] == -2) ++neg2;
            else if (a[pivot] == -4) ++neg4;
            else CHECK(false);
        }
        for (int j = 1; j < int(a.size()); ++j) {
            Int x = a[j];
            if (!x) continue;
            if (basis[j] == '1') CHECK(!__builtin_add_overflow(value, x, &value));
            if (tie) ++ties;
            else {
                CHECK(j <= d.wbase + index);
                if (j == 1) ++c;
                else if (j < d.wbase) ++b;
                else ++l;
            }
            u16(j);
            largest = std::max(largest, x < 0 ? -UInt(x) : UInt(x));
            UInt n = (UInt(x) << 1) ^ (x < 0 ? ~UInt(0) : 0);
            while (n >= 128) {
                buf.push_back(128 | (n & 127));
                n >>= 7;
            }
            buf.push_back(n);
        }
        CHECK(value == (tie ? public_bits : cone)[index] - '0');
        u16(0);
        if (buf.size() >= 1024 * 1024) write();
    }
public:
    explicit Expand(const D &dag) : d(dag), refs(d.size()), live(d.size()) {
        std::string witness;
        CHECK(std::cin >> public_bits >> witness >> cone);
        CHECK(int(public_bits.size()) == d.inputs + d.outputs);
        CHECK(int(witness.size()) == d.n && int(cone.size()) == d.n);
        basis = "01" + public_bits.substr(0, d.inputs) + witness;
        for (const auto &op : d.ops)
            for (int j = 0; j < op.count; ++j) ++refs[op.src[j]];
        for (int id : d.v) ++refs[id];
        for (int id : d.out) ++refs[id];
    }
    void run() {
        int nt = d.sim ? 0 : d.inputs;
        std::cout << "CW1 " << d.n << ' ' << d.idx << ' ' << d.inputs << ' '
                  << d.outputs << ' ' << nt << '\n';
        for (int i = 0; i < d.n; ++i) row(d.v[i], i, false);
        for (int j = 0; j < nt; ++j) row(d.wbase + j, j, true);
        for (int j = 0; j < d.outputs; ++j) row(d.out[j], d.inputs + j, true);
        write();
        for (int i = d.base; i < d.size(); ++i) CHECK(refs[i] == 0);
        unsigned bits = 0;
        while (largest) { ++bits; largest >>= 1; }
        std::cerr << l << ' ' << b << ' ' << c << ' ' << ties << ' ' << pos << ' '
                  << neg2 << ' ' << neg4 << ' ' << bits << '\n';
    }
};

template<class D, class Kind> void emit(Kind kind, bool matrix) {
    D d(kind);
    circuit(d, kind);
    Observe<D> observed(kind);
    observed.seen.resize(d.inputs);
    circuit(observed, kind);
    for (int count : observed.seen) CHECK(count == 1);
    auto raw = program(d);
    CHECK(raw == program(observed));
    std::cout << raw;
    if (matrix) Expand<D>(d).run();
    std::cout.flush();
    CHECK(std::cout.good());
}

// Symbolically execute the allocated register machine. Each register holds
// the ID of its most recent definition. Reconstruct every edge, including
// reads of reused slots, before expanding the resulting DAG.
static void stream_program(bool sim, bool matrix) {
    using namespace streaming;
    Program p(sim);
    Dag d(sim);
    CHECK(p.slots >= 2 && p.slots <= 65536);
    vector<int> regs(p.slots, -1);
    regs[0] = 0;
    regs[1] = 1;
    auto write = [&](int dest, int value) {
        CHECK(dest > 1 && dest < p.slots);
        regs[dest] = value;
    };
    auto read = [&](int src) {
        CHECK(src >= 0 && src < p.slots && regs[src] >= 0);
        return regs[src];
    };
    CHECK(int(p.input.size()) == (sim ? d.inputs : 0));
    for (int j = 0; j < int(p.input.size()); ++j) write(p.input[j], 2 + j);
    CHECK(int(p.gates.size()) == d.n);
    for (const auto &gate : p.gates) {
        write(gate.w, d.wbase + d.idx++);
        CHECK(gate.stop >= int(d.ops.size()) && gate.stop <= int(p.ops.size()));
        while (int(d.ops.size()) < gate.stop) {
            const auto &step = p.ops[d.ops.size()];
            Op op{};
            op.count = step.count;
            CHECK(op.count > 0 && op.count <= 9);
            for (int k = 0; k < op.count; ++k) {
                op.src[k] = read(step.src[k]);
                op.scale[k] = step.scale[k];
            }
            write(step.dest, d.size());
            d.ops.push_back(op);
        }
        d.v.push_back(read(gate.v));
    }
    CHECK(d.ops.size() == p.ops.size());
    for (auto slot : p.output) d.out.push_back(read(slot));
    std::cout << program(d);
    if (matrix) Expand<Dag>(d).run();
    std::cout.flush();
    CHECK(std::cout.good());
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    CHECK(argc == 4);
    std::string source(argv[1]), name(argv[2]), mode(argv[3]);
    bool sim = name == "simon", matrix = mode == "matrix";
    CHECK(sim || name == "sha256" || (name == "blake3" && source == "cuda-tensorcore"));
    CHECK(matrix || mode == "dag");
    if (source == "apple-metal") emit<opt::Dag>(sim, matrix);
    else if (source == "linux-avx512-vulkan-xdna2") emit<x86_backend::Dag>(sim, matrix);
    else if (source == "streaming-low-ram") stream_program(sim, matrix);
    else if (source == "cuda-tensorcore")
        emit<cuda_backend::Dag>(sim ? cuda_backend::SIMON :
                                name == "blake3" ? cuda_backend::BLAKE : cuda_backend::SHA16, matrix);
    else {
        CHECK(source == "cuda-tensorcore_sha64" && !sim);
        emit<cuda_backend::Dag>(cuda_backend::SHA64, matrix);
    }
}
