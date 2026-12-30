#pragma once
#if !defined(VERIFIER_ONLY) || defined(CONE_TEST)
// Used by parameter generation and by the prover at setup. The verifier
// only has the digest and packed transpose, never a path from a proof.
static void loadCircuit(Dag &d, Kind kind) {
    CHECK(d.kind == kind);
    if (!d.work.stem) {
        circuit(d, kind);
        return;
    }
    std::ifstream in(string(d.work.stem) + ".cone", std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    auto word = [&]() {
        u32 v;
        in.read(reinterpret_cast<char *>(&v), sizeof(v));
        return v;
    };
    string header = string("CONE1 ") + d.work.key + "\n";
    for (char c : header)
        require(in.get() == c, "descriptor header");
    for (int v : {d.n, d.inputs, d.outputs, d.work.ties})
        require(word() == u32(v), "descriptor dimensions");
    u32 count = word();
    require(count && count <= 2u * d.n, "descriptor length");
    d.v.resize(d.n);
    d.out.resize(d.outputs);
    for (auto *ids : {&d.v, &d.out})
        for (int &id : *ids) {
            auto x = word();
            require(x < d.base + count, "descriptor wire");
            id = int(x);
        }
    vector<bool> seen(d.base + count);
    for (int i = 0; i < d.n; i++) {
        require(!seen[d.v[i]] && (i >= d.work.ties || d.v[i] == d.wbase + i),
                "duplicate or misplaced row");
        seen[d.v[i]] = true;
    }
    for (u32 i = 0; i < count; i++) {
        Op op{};
        op.count = in.get();
        require(1 <= op.count && op.count <= 9, "descriptor arity");
        for (int j = 0; j < op.count; j++) {
            u32 id = word();
            require(id && id < d.base + i, "non-topological source");
            // Tied inputs are private W slots. Only fixed-key SIMON uses
            // external input variables directly (its public plaintext).
            require(id == 1 || id >= u32(d.wbase) || d.sim, "unbound source");
            op.src[j] = int(id);
            int k = i8(in.get());
            require(k == 1 || k == -1 || k == -2 || k == -4 || k == 2, "descriptor scale");
            op.scale[j] = k;
        }
        d.ops.push_back(op);
    }
    require(in.peek() == EOF, "trailing descriptor bytes");
    auto digest = coneDigest(d);
    const char *hex = "0123456789abcdef";
    for (size_t i = 0; i < digest.size(); i++)
        require(hex[digest[i] >> 4] == d.work.sha256[2 * i] &&
                hex[digest[i] & 15] == d.work.sha256[2 * i + 1], "wrong CONE1 digest");
}

// Independent diagnostic: ripple one addend at a time on packed Boolean
// planes, bypassing the generated compressor tree. Never store a signed
// Horner intermediate as a bit. Compare output bytes as well as padded W/V.
template<class U>
static void referencePlanes(const Dag &d, const U *p, U *w, U *v, int stride) {
    vector<U> x(d.size());
    x[1] = ~U(0);
    for (int i = 0; i < d.inputs; ++i)
        x[2 + i] = p[i * stride];
    for (int i = 0; i < d.work.ties; ++i)
        x[d.wbase + i] = x[2 + i];
    for (int i = 0; i < int(d.ops.size()); ++i) {
        U bits[36]{};
        auto put = [&](U a, int j) {
            while (a) {
                CHECK(j < 36);
                U carry = a & bits[j];
                bits[j++] ^= a;
                a = carry;
            }
        };
        if (d.weighted()) {
            int start = i;
            while (d.v.at(d.work.ties + i) != d.base + i)
                ++i;
            int n = i - start + 1;
            CHECK(n <= 34);
            for (int j = start; j <= i; j++) {
                const Op &o = d.ops[j];
                for (int k = 1 + (j != start); k < o.count; k++)
                    put(x[o.src[k]], i - j);
            }
            for (int j = 0; j < n; j++)
                x[d.wbase + d.work.ties + start + j] = bits[1 + j];
            CHECK(!bits[n + 1]);
        } else {
            const Op &o = d.ops[i];
            for (int k = 0; k < o.count; k++) {
                int src = o.src[k], a = o.scale[k];
                if (a == 1)
                    put(x[src], 0);
                else if (a == -1)
                    bits[0] ^= x[src];
                else
                    x[src] = bits[a == -4 ? 2 : 1];
            }
        }
        x[d.base + i] = bits[0];
    }
    for (int i = 0; i < d.n; ++i) {
        w[i * stride] = x[d.wbase + i];
        v[i * stride] = x[d.v[i]];
    }
    for (int i = 0; i < d.outputs; ++i)
        CHECK(x[d.out[i]] == p[(d.inputs + i) * stride]);
}

static void referenceTrace(const Dag &d, const Statement &s, Shared<u32> &w, Shared<u32> &v) {
    if (!d.work.stem)
        return trace(s, w, v);
    par(K, [&](int c) {
        auto run = [&]<class U>() {
            int stride = s.lanes / (8 * sizeof(U));
            auto p = reinterpret_cast<const U *>(s.pub.data() + c * (s.inputs + s.outputs) * s.words);
            auto a = w.p + c * s.stride(), b = v.p + c * s.stride();
            std::fill_n(a, s.stride(), 0u);
            std::fill_n(b, s.stride(), 0u);
            for (int j = 0; j < stride; j++)
                referencePlanes(d, p + j, reinterpret_cast<U *>(a) + j,
                                reinterpret_cast<U *>(b) + j, stride);
        };
        if (s.lanes >= 64)
            run.template operator()<u64>();
        else
            run.template operator()<u16>();
    });
}
#endif
