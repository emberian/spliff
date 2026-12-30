#pragma once
#include "base.hpp"

// Trusted benchmark descriptors. Solve the -2 and -4 carry terms in
// topological order, retaining the affine program for independent checks.
struct Cone {
    struct Op {
        int lo = 0, hi = 0, n = 0;
        int src[9], scale[9];
    };
    int n, inputs, ties, base, rows;
    vector<Op> ops;
    vector<int> v, outputs;
    Digest id;
    string name;

    explicit Cone(const string &file) {
        auto data = readfile(file);
        Hash h("cone");
        h.bind(data);
        id = h.digest();
        auto nl = std::find(data.begin(), data.end(), '\n');
        check(nl != data.end() && nl - data.begin() > 6 && !memcmp(data.data(), "CONE1 ", 6), "CONE1 magic");
        name = string(data.begin() + 6, nl);
        size_t pos = nl - data.begin() + 1;
        auto byte = [&]() {
            check(pos < data.size(), "CONE1 truncated");
            return data[pos++];
        };
        auto word = [&]() {
            u32 x = 0;
            for (int j = 0; j < 4; j++)
                x |= u32(byte()) << (8 * j);
            check(x <= 1000000, "CONE1 size");
            return int(x);
        };
        n = word();
        inputs = word();
        int out = word();
        ties = word();
        int count = word();
        check(n > 0 && inputs <= 4096 && out > 0 && out <= 4096 && ties <= inputs && ties <= n,
              "CONE1 shape");
        base = 2 + inputs + n;
        rows = n + inputs - ties;
        check(rows <= H && rows % 64 == 0, "CONE1 row layout");
        v.resize(n);
        outputs.resize(out);
        auto wire = [&]() {
            int i = word();
            check(i < base + count, "CONE1 wire");
            return i;
        };
        for (int &i : v)
            i = wire();
        for (int &i : outputs)
            i = wire();
        vector<u8> known(base + count);
        std::fill_n(known.begin(), 2 + inputs + ties, 1);
        ops.resize(count);
        for (int i = 0; i < count; i++) {
            Op &op = ops[i];
            int arity = byte();
            check(arity > 0 && arity <= 9, "CONE1 arity");
            int bound = 0;
            for (int j = 0; j < arity; j++) {
                int src = wire(), k = i8(byte());
                check(src && src < base + i && k, "CONE1 DAG");
                if (!known[src]) {
                    check((k == -2 && !op.lo) || (k == -4 && !op.hi), "CONE1 carry");
                    (k == -2 ? op.lo : op.hi) = src;
                } else {
                    bound += std::abs(k);
                    op.src[op.n] = src;
                    op.scale[op.n++] = k;
                }
            }
            check(bound <= 7 && (!op.hi || op.lo), "CONE1 affine bound");
            if (op.lo)
                known[op.lo] = 1;
            if (op.hi)
                known[op.hi] = 1;
            known[base + i] = 1;
        }
        check(pos == data.size() && std::count(known.begin(), known.end(), 0) == 0, "CONE1 coverage");
    }

    // Each word computes a gate for 64 inputs. All inputs use a public
    // fixture XOF in this driver. Untied inputs get their own W and V rows.
    void eval(const Hash &fixture, int batch, u64 *w, u64 *virt, int first, int count, u64 *out,
              vector<u64> &m) const {
        m.resize(base + ops.size());
        m[0] = 0;
        m[1] = ~u64(0);
        fixture.fill(m.data() + 2, inputs, u64(batch) * inputs * 8);
        eval64(m.data() + 2, w, virt, first, count, out, m);
    }
    void eval64(const u64 *inputs64, u64 *w, u64 *virt, int first, int count, u64 *out,
                vector<u64> &m) const {
        check(first >= 0 && first <= rows && count >= 0 && count <= rows - first, "CONE1 row range");
        m.resize(base + ops.size());
        m[0] = 0;
        m[1] = ~u64(0);
        if (inputs64 != m.data() + 2)
            std::copy_n(inputs64, inputs, m.data() + 2);
        std::copy_n(m.data() + 2, ties, m.data() + 2 + inputs);
        int idx = base;
        for (auto &op : ops) {
            u64 a = 0, b = 0, c = 0;
            for (int i = 0; i < op.n; i++) {
                u64 x = m[op.src[i]];
                int k = op.scale[i];
                for (int j = 0; j < std::abs(k); j++) {
                    u64 carry = (k < 0 ? ~a : a) & x;
                    c ^= (k < 0 ? ~b : b) & carry;
                    a ^= x;
                    b ^= carry;
                }
            }
            check((op.lo || !b) && (op.hi || !c), "CONE1 non-bit");
            if (op.lo)
                m[op.lo] = b;
            if (op.hi)
                m[op.hi] = c;
            m[idx++] = a;
        }
        for (int i = 0; i < count; i++) {
            int r = first + i;
            w[i] = r < n ? m[2 + inputs + r] : m[2 + ties + r - n];
            if (virt)
                virt[i] = r < n ? m[v[r]] : w[i];
        }
        if (out)
            for (size_t i = 0; i < outputs.size(); i++)
                out[i] = m[outputs[i]];
    }
    static void transpose(u64 *x) {
        u64 mask = 0x5555555555555555ULL;
        for (int k = 1; k <= 32; k *= 2) {
            for (int i = 0; i < 64; i += 2 * k)
                for (int j = i; j < i + k; j++) {
                    u64 t = ((x[j] >> k) ^ x[j + k]) & mask;
                    x[j] ^= t << k;
                    x[j + k] ^= t;
                }
            if (k < 32)
                mask ^= mask << (2 * k);
        }
    }
    // A lane occupies 'rows' contiguous bits. One forward evaluation
    // produces 64 adjacent columns, then transpose into ring words.
    void tile(int lanes, int b, int panel, const Hash &fixture, u64 *w, u64 *virt, u64 *out) const {
        int start = b * H, end = std::min(start + H, rows * lanes);
        int begin = start / rows, span = (end - 1) / rows - begin + 1;
        if (end < start + H) {
            std::fill_n(w, PANEL * L, 0);
            if (virt)
                std::fill_n(virt, PANEL * L, 0);
        }
        par(4 * span, [&](int job) {
            thread_local vector<u64> m, tmp, vt;
            int lane = begin + job / 4, col = job % 4 * 64;
            int batch = (4 * panel + job % 4) * lanes + lane;
            int r = std::max(start, lane * rows);
            int count = std::min(end, (lane + 1) * rows) - r;
            tmp.resize(count);
            if (virt)
                vt.resize(count);
            eval(fixture, batch, tmp.data(), virt ? vt.data() : nullptr, r % rows, count,
                 out && r % rows == 0 ? out + batch * outputs.size() : nullptr, m);
            for (int i = 0; i < count; i += 64) {
                transpose(&tmp[i]);
                if (virt)
                    transpose(&vt[i]);
                for (int j = 0; j < 64; j++) {
                    int index = (col + j) * L + (r - start + i) / 64;
                    w[index] = tmp[i + j];
                    if (virt)
                        virt[index] = vt[i + j];
                }
            }
        });
    }
};
