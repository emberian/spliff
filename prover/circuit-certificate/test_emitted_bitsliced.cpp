// c++ -O2 -std=c++20 -I DIR test_emitted_bitsliced.cpp -o check && ./check DIR
// Add -DTEST_COMPACT for --compact or -DTEST_ZKEVM for Osaka.
#ifdef TEST_ZKEVM
#include "emitted_zkevm_bitsliced.hpp"
#else
#include "emitted_cones_bitsliced.hpp"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using std::string, std::vector, std::filesystem::path;
using U = std::uint32_t;
using Word = std::uint64_t;
using Integer = std::int64_t;

static void check(bool ok, const string &what) {
    if (!ok) throw std::runtime_error(what);
}

struct Reader {
    std::ifstream file;
    explicit Reader(const path &p) : file(p, std::ios::binary) {
        check(bool(file), "missing " + p.string());
        file.exceptions(std::ios::failbit | std::ios::badbit);
    }
    U get(U bytes = 4) {
        U x = 0;
        for (U i = 0; i < bytes; ++i) x |= U(file.get()) << (8*i);
        return x;
    }
    string str(U size) {
        string s(size, ' ');
        file.read(s.data(), size);
        return s;
    }
    string line() {
        string s;
        std::getline(file, s);
        return s;
    }
};

struct Term {
    U src;
    int k;
    bool operator==(const Term &) const = default;
};
struct Cone {
    string key;
    U n, inputs, ties;
    vector<U> rows, out;
    vector<vector<Term>> ops;
    bool operator==(const Cone &) const = default;
    U wb() const { return 2 + inputs; }
    U base() const { return wb() + n; }

    explicit Cone(const path &p, bool binary = false) {
        Reader r(p);
        U width = 4;
        if (binary) {
            check(r.str(6) == "BCONE1", "binary magic");
            width = r.get(1);
            check(width == 2 || width == 3, "wire width");
            key = r.str(r.get(1));
        } else {
            check(r.str(6) == "CONE1 ", "cone magic");
            key = r.line();
        }
        U size = binary ? 2 : 4;
        n = r.get(size);
        inputs = r.get(size);
        U q = r.get(size);
        ties = r.get(size);
        U count = r.get();
        check(n && n < 65536 && inputs < 65536 && q < 65536 && count <= 1000000 &&
              ties <= std::min(n, inputs), "dimensions");
        rows.resize(n);
        out.resize(q);
        for (auto *ids : {&rows, &out}) for (U &id : *ids) {
            id = r.get(width);
            check(id < base()+count, "row/output id");
        }
        for (U i = 0; i < count; ++i) {
            U arity = r.get(1);
            check(arity && arity <= 9, "arity");
            auto &op = ops.emplace_back();
            while (arity--) {
                U id = r.get(width);
                int k = int(r.get(1));
                check(id && id < base()+i && k, "term");
                op.push_back({id, k < 128 ? k : k-256});
            }
        }
        check(r.file.peek() == EOF, "trailing bytes");
    }

    Integer affine(const vector<Integer> &m, U j) const {
        Integer s = 0;
        for (auto [id,k] : ops[j]) s += m[id]*k;
        return s;
    }

    // Solve with fresh slots zero, then replay the original signed equations.
    // In a Horner group only the last op is required to be Boolean.
    void solve(vector<Integer> &m, bool compact) const {
        for (U i = 0; i < ties; ++i) m[wb()+i] = m[2+i];
        U start = 0;
        for (U j = 0; j < ops.size(); ++j) {
            Integer s = affine(m,j);
            if (compact) {
                m[base()+j] = s;
                if (rows.at(ties+j) != base()+j) continue;
                U width = j-start+2;
                if (width >= 63 || s < 0 || (s >> width)) throw std::runtime_error("weighted range");
                for (U i = start; i <= j; ++i) m[wb()+ties+i] = (s >> (i-start+1)) & 1;
                for (U i = start; i <= j; ++i) m[base()+i] = affine(m,i);
                start = j+1;
            } else {
                for (auto [id,k] : ops[j]) {
                    if (k == -2) m[id] = (s >> 1) & 1;
                    if (k == -4) m[id] = (s >> 2) & 1;
                }
                m[base()+j] = affine(m,j);
            }
        }
        check(!compact || start == ops.size(), "unfinished sum");
    }
};

struct Gate {
    U tag;
    vector<U> args;
};

struct Meta {
    U hints;
    vector<Gate> gates;
    Meta(const path &p, const Cone &d) {
        Reader r(p);
        check(r.line() == "ZMETA1 " + d.key, "metadata key");
        hints = r.get();
        U count = r.get();
        r.get(); r.get(); // port counts, unused in witness generation
        check(hints <= d.n && count <= d.n, "metadata dimensions");
        U n = 0;
        for (U i = 0; i < count; ++i) {
            U tag = r.get(1);
            Gate g{tag, vector<U>(std::array{1,2,3,7}.at(tag))};
            for (U &arg : g.args) arg = r.get();
            gates.push_back(std::move(g));
            n += 1 + (tag == 3);
        }
        check(n == d.n, "gate count");
    }

    void solve(const Cone &d, vector<Integer> &m, const vector<Word> &h, U lane) const {
        U w = d.wb(), j = 0;
        for (auto &g : gates) {
            if (g.tag == 0) {
                m[w] = w < d.wb()+d.ties ? m[w-d.inputs] : (h.at(g.args[0]) >> lane) & 1;
                ++w;
                continue;
            }
            U sum = 0;
            for (auto id : g.args) {
                while (d.base()+j <= id) {
                    m[d.base()+j] = d.affine(m,j);
                    ++j;
                }
                sum += m.at(id) & 1;
            }
            m[w++] = (sum >> 1) & 1;
            if (g.tag == 3) m[w++] = sum >> 2;
        }
    }
};

static void compare(const string &name, const char *kind, U i, U lane, Word got, Integer expected) {
    if (Integer((got >> lane) & 1) != expected)
        throw std::runtime_error(name + " " + kind + "[" + std::to_string(i) +
                                 "] lane " + std::to_string(lane));
}

template<class Run>
static void test(const string &name, const Cone &d, const Meta *meta, bool compact, Run run) {
    vector<Word> p(d.inputs), h(meta ? meta->hints : 0), m(d.base()+d.ops.size()), v(d.n), out(d.out.size());
    std::mt19937_64 rng(0x1bc5e71d);
    for (U batch = 0; batch < 4; ++batch) {
        for (auto *inputs : {&p,&h}) for (auto &x : *inputs)
            x = batch ? rng() : ((rng() & ~Word(3)) | 2); // include all-zero and all-one lanes
        for (auto *dst : {&m,&v,&out}) for (auto &x : *dst) x = rng();
        run(p.data(),h.data(),m.data(),v.data(),out.data());
        vector<Integer> ref(m.size());
        for (U lane = 0; lane < 64; ++lane) {
            std::fill(ref.begin(),ref.end(),0);
            ref[1] = 1;
            for (U i = 0; i < p.size(); ++i) ref[2+i] = (p[i] >> lane) & 1;
            if (meta) meta->solve(d,ref,h,lane);
            else d.solve(ref,compact);
            // Re-evaluate every affine wire with the final W fixed.
            for (U i = 0; i < d.ops.size(); ++i) ref[d.base()+i] = d.affine(ref,i);
            for (U i = 0; i < d.n; ++i) {
                compare(name,"W",i,lane,m[d.wb()+i],ref[d.wb()+i]);
                Integer row = ref[d.rows[i]];
                compare(name,"V",i,lane,v[i],meta ? row & 1 : row);
            }
            for (U i = 0; i < d.out.size(); ++i)
                compare(name,"out",i,lane,out[i],ref[d.out[i]]);
            if (meta) for (U i = 0; i < m.size(); ++i)
                compare(name,"wire",i,lane,m[i],ref[i] & 1);
        }
    }
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    U reps = 0;
    double seconds;
    do {
        for (U k = 0; k < 32; ++k) {
            run(p.data(),h.data(),m.data(),v.data(),out.data());
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        reps += 32;
        seconds = std::chrono::duration<double>(Clock::now()-start).count();
    } while (seconds < 0.04);
    double rate = 64.0*reps/seconds;
    bool hash = !meta && (name.starts_with("sha256") || name.starts_with("blake3"));
    std::cout << "PASS  " << name << " 4 x 64 lanes, " << d.n << " W/V rows, "
              << rate*2*d.n/1e9 << " Gbit/s (W+V), " << rate
              << (hash ? " hashes/s" : " instances/s") << '\n';
}

int main(int argc, char **argv) try {
    check(argc == 2, "expected descriptor directory");
    path dir(argv[1]);
#ifdef TEST_ZKEVM
    using namespace zkevm_bitsliced;
#define TABLE(name) { \
    Cone d(dir / #name ".cone"); \
    check(d == Cone(dir / #name ".bcone", true), #name " binary round trip"); \
    Meta z(dir / #name ".zmeta",d); \
    check(d.key == #name && d.inputs == name::inputs && d.n == name::n && \
          d.wb() == name::wbase && d.base()+d.ops.size() == name::wires && \
          z.hints == name::hint_count, #name " layout"); \
    std::cout << "PIN " #name ".cone " << name::cone_sha256 << '\n' \
              << "PIN " #name ".zmeta " << name::zmeta_sha256 << '\n'; \
    test(#name,d,&z,false,[&](auto p, auto h, auto m, auto v, auto out) { \
        name::eval(p,h,m,v); \
        for (U i = 0; i < d.out.size(); ++i) out[i] = m[d.out[i]]; \
    }); \
}
    ZKEVM_FOR_EACH_CONE(TABLE)
#else
    using namespace spliff_bitsliced;
#define CORE(name, file, compact) { \
    Cone d(dir / file ".cone"); \
    check(d.inputs == name::inputs && d.n == name::n && d.out.size() == name::outputs, file " layout"); \
    std::cout << "PIN " file ".cone " << name::cone_sha256 << '\n'; \
    test(file,d,nullptr,compact,[&](auto p, auto, auto m, auto v, auto out) { \
        name::eval(p,m+d.wb(),v,out); \
    }); \
}
#ifdef TEST_COMPACT
    CORE(sha256_compact, "sha256-compact", true)
    CORE(blake3_compact, "blake3-compact", true)
#else
    CORE(sha256, "sha256", false)
    CORE(blake3, "blake3", false)
#endif
    CORE(simon128, "simon128", false)
    CORE(rv64im, "rv64im", false)
#endif
} catch (const std::exception &e) {
    std::cerr << "FAIL  " << e.what() << '\n';
    return 1;
}
