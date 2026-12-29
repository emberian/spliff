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
#include <map>
#include <span>
#include <stdexcept>
#include <cstring>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#define CHECK(test) do { if (!(test)) { \
    std::cerr << __FILE__ << ':' << __LINE__ << " failed " #test "\n"; std::exit(1); \
} } while (false)
#define SPLIFF_CHECK CHECK
namespace runtime {
using std::array, std::string, std::vector;
using u8 = uint8_t;
using i8 = int8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using i128 = __int128_t;
// Digest fields are unused by the gate interpreter. The Python harness
// separately authenticates the complete file and emitted operator.
array<u8, 32> sha256_file_bytes(const u8 *, size_t) { return {}; }
array<u8, 32> blake3_raw_digest(const u8 *, size_t) { return {}; }
}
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

// Independent lowering of the Lean rvMulRow and rvXor order using the
// same gate interface as the native packed and symbolic SHA emitters.
struct RvDag : x86_backend::Dag {
    RvDag() : Dag(false) {
        inputs = 192;
        outputs = 64;
        n = 4416;
        wbase = 2 + inputs;
        base = wbase + n;
    }
};
template<class B> void rv_block(B &q) {
    using Word = std::array<typename B::X, 64>;
    Word x, y, acc;
    for (int i = 0; i < 64; ++i) x[i] = q.input(i, true);
    for (int i = 0; i < 64; ++i) y[i] = q.input(64 + i, true);
    for (int i = 0; i < 64; ++i) acc[i] = q.input(128 + i, true);
    for (int i = 0; i < 64; ++i) {
        auto carry = q.zero();
        for (int j = i; j < 64; ++j) {
            auto product = q.gate(x[j - i], y[i]).first;
            auto [next, sum] = q.gate(acc[j], product, carry);
            acc[j] = sum;
            carry = next;
        }
    }
    for (int i = 0; i < 64; ++i) q.output(q.gate(acc[i], y[i]).second, 192 + i);
    CHECK(q.idx == 4416);
}

// SemVM hardwires the IV and emits rotated XOR rows in destination
// order. Match the specialized circuit by its ordered gate inputs, then
// check the corresponding carry, parity and output planes under that map.
static void check_sem(const runtime::ConeDesc &c, const vector<uint64_t> &io,
                      const vector<uint64_t> &w, const vector<uint64_t> &v) {
    sem::Dag d(8);
    std::array<sem::Word, 8> input;
    for (int i = 0; i < 8; ++i) input[i] = d.input(i);
    auto outputs = d.blake3_compress(input);
    CHECK(unsigned(d.n) + 256 == c.n && int(d.v.size()) == d.n);
    vector<uint64_t> mem(d.sz);
    std::copy_n(io.data() + 256, 512, mem.data() + 2);
    CHECK(d.evaluate(mem.data()));
    vector<int> id(c.total_wires(), -1);
    id[0] = 0;
    id[1] = 1;
    for (int i = 0; i < 256; ++i) {
        CHECK(io[i] == 0 || io[i] == UINT64_MAX);
        id[c.wbase + i] = io[i] != 0;
    }
    std::multimap<std::array<int, 3>, int> gates;
    for (auto op : d.ops) {
        auto a = d.args.data() + op.src;
        if (op.kind == sem::Dag::Pin) {
            CHECK(op.w < 512 && a[0] == 2 + op.w);
            id[c.wbase + 256 + op.w] = op.out;
            CHECK(mem[op.out] == w[256 + op.w] && d.v[op.w] == op.out);
        } else {
            CHECK(op.kind == sem::Dag::Gate && op.width == 1 && op.count == 3);
            CHECK(d.v[op.w] == op.out);
            std::array<int, 3> key{a[0], a[1], a[2]};
            std::sort(key.begin(), key.end());
            gates.emplace(key, op.out);
        }
    }
    for (unsigned i = 0; i < c.ops.size(); ++i) {
        auto &op = c.ops[i];
        CHECK(op.count >= 1 && op.count <= 4 && op.scale[op.count - 1] == -2);
        std::array<int, 3> key{};
        for (int k = 0; k < op.count - 1; ++k) {
            CHECK(op.scale[k] == 1 && id[op.src[k]] >= 0);
            key[k] = id[op.src[k]];
        }
        std::sort(key.begin(), key.end());
        auto it = gates.lower_bound(key);
        CHECK(it != gates.end() && it->first == key);
        int z = it->second;
        gates.erase(it);
        id[c.base + i] = z;
        id[op.src[op.count - 1]] = z + 1;
        CHECK(mem[z] == v[768 + i] && mem[z + 1] == w[768 + i]);
    }
    CHECK(gates.empty());
    for (int i = 0; i < 256; ++i)
        CHECK(id[c.out_wires[i]] == outputs[i / 64][i % 64]);
}

// Compare ordered terms before running any sample lanes. In particular,
// identical Boolean results cannot hide a changed coefficient or tie.
template<class D>
static void check_graph(const runtime::ConeDesc &c, const D &d) {
    CHECK(d.idx == int(c.n) && d.inputs == int(c.inputs) && d.outputs == int(c.outputs));
    CHECK(c.ties == (d.sim ? 0 : c.inputs) && d.ops.size() == c.ops.size());
    CHECK(std::equal(c.v_rows.begin(), c.v_rows.end(), d.v.begin(), d.v.end(),
                     [](unsigned i, int j) { return int(i) == j; }));
    CHECK(std::equal(c.out_wires.begin(), c.out_wires.end(), d.out.begin(), d.out.end(),
                     [](unsigned i, int j) { return int(i) == j; }));
    for (size_t i = 0; i < c.ops.size(); ++i) {
        auto &a = c.ops[i];
        auto &b = d.ops[i];
        CHECK(a.count == b.count);
        for (int j = 0; j < a.count; ++j)
            CHECK(int(a.src[j]) == b.src[j] && a.scale[j] == b.scale[j]);
    }
}

static void check_packed(const std::string &name) {
    using namespace runtime;
    u32 size;
    CHECK(std::cin.read(reinterpret_cast<char *>(&size), sizeof(size)) && size <= (1 << 22));
    vector<u8> bytes(size);
    CHECK(std::cin.read(reinterpret_cast<char *>(bytes.data()), size));
    auto c = ConeDesc::from_bytes(bytes);
    vector<u64> io(c.inputs + c.outputs), w(c.extended_w_rows()), v(w.size()), scratch;
    CHECK(std::cin.read(reinterpret_cast<char *>(io.data()), c.inputs * sizeof(u64)));
    c.eval_64lanes(io.data(), 1, w.data(), v.data(), 1, io.data() + c.inputs, scratch);
    for (u32 i = c.n; i < w.size(); ++i)
        CHECK(w[i] == v[i] && w[i] == io[i - c.n + std::max(c.pub_in_bits, c.ties)]);
    w.resize(c.n);
    v.resize(c.n);
    auto compare = [&]<class Packed>(auto &&dag, auto fn) {
        fn(dag);
        check_graph(c, dag);
        vector<u64> carry(c.n), rows(c.n);
        Packed p{io.data(), carry.data(), rows.data(), 1};
        fn(p);
        CHECK(p.idx == int(c.n) && carry == w && rows == v);
    };
    if (name == "rv64im") {
        compare.operator()<x86_backend::Packed<u64>>(RvDag{}, [](auto &p) { rv_block(p); });
    } else {
        bool sim = name == "simon", blake = name == "blake3";
        auto cuda = [&](cuda_backend::Kind kind) {
            compare.operator()<cuda_backend::Packed>(cuda_backend::Dag(kind),
                [&](auto &p) { cuda_backend::circuit(p, kind); });
        };
        cuda(sim ? cuda_backend::SIMON : blake ? cuda_backend::BLAKE : cuda_backend::SHA16);
        if (!blake && !sim) cuda(cuda_backend::SHA64);
        if (blake) check_sem(c, io, w, v);
        else compare.operator()<x86_backend::Packed<u64>>(x86_backend::Dag(sim),
            [&](auto &p) { x86_backend::circuit(p, sim); });
    }
    for (auto p : {&w, &v, &io})
        std::cout.write(reinterpret_cast<const char *>(p->data()), p->size() * sizeof(u64));
    CHECK(std::cout.good());
}

int main(int argc, char **argv) {
    std::ios::sync_with_stdio(false);
    if (argc >= 3 && std::string(argv[1]) == "packed") {
        for (int i = 2; i < argc; ++i) check_packed(argv[i]);
        CHECK(std::cin.peek() == EOF);
        return 0;
    }
    CHECK(argc == 4);
    std::string source(argv[1]), name(argv[2]), mode(argv[3]);
    bool sim = name == "simon", matrix = mode == "matrix";
    if (name == "rv64im") {
        CHECK(source == "libspliff");
        RvDag d;
        rv_block(d);
        std::cout << program(d);
        if (matrix) Expand<RvDag>(d).run();
        return 0;
    }
    CHECK(sim || name == "sha256" || (name == "blake3" && source == "cuda-tensorcore"));
    CHECK(matrix || mode == "dag");
    if (source == "linux-avx512-vulkan-xdna2") emit<x86_backend::Dag>(sim, matrix);
    else if (source == "streaming-low-ram") stream_program(sim, matrix);
    else if (source == "cuda-tensorcore")
        emit<cuda_backend::Dag>(sim ? cuda_backend::SIMON :
                                name == "blake3" ? cuda_backend::BLAKE : cuda_backend::SHA16, matrix);
    else {
        CHECK(source == "cuda-tensorcore_sha64" && !sim);
        emit<cuda_backend::Dag>(cuda_backend::SHA64, matrix);
    }
}
