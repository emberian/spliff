#pragma once
#include "mul384.hpp"

struct PackedLeaf {
    static constexpr int K = 256, T = 18;
    const slot::Claim &claim;
    slot::Layout l;
    int rows, n;
    size_t products, quorum;
    SharedBuf<u32> w, v, g{K * K};
    SharedBlockB4Key key{7, false, true};
    slot::bridge::Lift lift{key};
    SharedBlockBin1 bin;
    Int8Folder fold;
    vector<i8> noise;
    vector<u32> c;
    vector<i32> folded;
    Weights weights = Weights(3 * rows / 32), eval = Weights(3 * K);
    Ptr bits{}, masks{}, images{}, tw{}, alpha{}, z{};
    explicit PackedLeaf(const slot::Claim &claim, size_t p, size_t q)
        : claim(claim), l(claim.count), rows(l.height), n(rows / H), products(p), quorum(q),
          w(size_t(K) * rows / 32), v(w.n), fold(K, T, rows), noise(K * n * 5376), c(K * n * 3584),
          folded(rows * T) {}

    void commit_b4() {
        constexpr u128 cuts[] = {
#include "cdt.inc"
        };
        auto seed = os_urandom_32();
        masks = alloc<i8>(noise.size());
        images = alloc<u32>(c.size());
        tw = upload(key.tw.p, 512);
        Frame frame;
        launch("slot_noise", {int(noise.size() / 384)}, 128, upload(seed.data(), 32),
               upload(cuts, std::size(cuts)), masks, int(std::size(cuts)), int(noise.size()));
        read(noise.data(), masks, noise.size());
        // Independent BLAKE3 XOF and CDT check, including sign bits.
        blake3_hasher h;
        blake3_hasher_init(&h);
        blake3_hasher_update(&h, seed.data(), 32);
        u8 sample[64];
        blake3_hasher_finalize(&h, sample, 64);
        for (int i = 0; i < 3; i++) {
            u128 u;
            memcpy(&u, sample + 16 * i, 16);
            int mag = 0;
            for (auto cut : cuts)
                mag += u >= cut;
            require(noise[i] == (sample[48] & (1 << i) ? -mag : mag), "B4 CDT");
        }
        CUdeviceptr constants;
        size_t bytes;
        check(cuModuleGetGlobal(&constants, &bytes, dev::device().module, "tw"));
        require(bytes == key.tw.byte_size(), "B4 twiddles");
        dev::write(constants, key.tw.p, key.tw.n);
        launch("b4Image", {K * n / 4}, 256, bits, upload(key.compressed.p, key.compressed.n), images);
        vector<Shoup31> blind(key.blind_freq.size());
        for (size_t i = 0; i < blind.size(); i++)
            blind[i] = make_shoup31(key.blind_freq[i], P_B4[i / (14 * 1792)]);
        auto a = upload(blind.data(), blind.size());
        auto scratch = alloc<u32>(size_t(K) * n * 5376);
        for (int h = 0; h < 2; h++) {
            launch("mask_ntt", {K * n * 21}, 256, masks, tw, scratch, h);
            launch("mask_image", {K * n * 7}, 256, scratch, a, images, h);
        }
        read(c.data(), images, c.size());
    }
    void check_products(Hash h) {
        h.put(products);
        F x = SampleFp3(h).field();
        array<F, 47> powers{F::one()};
        F bias{};
        for (int i = 1; i < 47; i++) {
            powers[i] = powers[i - 1] * x;
            bias = bias + powers[i - 1].times(radix384::bias);
        }
        auto eval = [&](const u64 *p) {
            F y{};
            for (int k = 0; k < 24; k++)
                y = y + powers[k].times(radix384::limb(p, k));
            return y;
        };
        auto prime = eval(radix384::prime);
        par_for(products, [&](int i) {
            auto p = (const u64 *)w.p + (i % 256) * (rows / 64) + l.end / 64 + (i / 256) * 40;
            F carry{};
            for (int k = 0; k < 46; k++) {
                int j = 24 + 22 * k / 64, b = 22 * k % 64;
                u64 a = p[j] >> b;
                if (b > 42)
                    a |= p[j + 1] << (64 - b);
                carry = carry + powers[k].times(a & 0x3fffff);
            }
            SPLIFF_CHECK(eval(p) * eval(p + 6) - eval(p + 12) * prime - eval(p + 18) ==
                         (F::from(65536) - x) * (carry - bias));
        });
    }
    void evaluate(int index) {
        Frame frame;
        int m = rows / 32;
        auto a = upload(weights.data() + index * m, m), dst = alloc<F>(64 * K);
        launch("evaluate", {K, 16}, 128, bits, a, dst, m);
        Weights part(64 * K);
        read(part.data(), dst, part.size());
        for (int j = 0; j < K; j++) {
            F v{};
            for (int p = 0; p < 64; p++)
                v = v + part[p * K + j];
            eval[index * K + j] = v;
        }
    }

    static Pair gate_pair(Pair a, Pair b) { return {a.x * b.y + b.x * a.y, a.y * b.y}; }
    // Private account and byte fractional trees use four coefficients
    // per round. The public joint argument has its own two-field codec.
    static std::pair<Weights, Pair> gkr(Hash &tr, vector<Pair> &tree, int size) {
        fraction_tree(tree, size);
        Pair claim = tree[1];
        require(claim.x == F{} && claim.y != F{}, "private LogUp root");
        tr.put(claim);
        Weights point;
        for (int m = 1; m < size; m *= 2) {
            auto rho = SampleFp3(tr).field();
            F target = claim.x + rho * claim.y;
            auto eq = build_eq_fp3(point);
            vector<Pair> v(tree.begin() + 2 * m, tree.begin() + 4 * m);
            F equality = F::one();
            Weights next;
            for (int n = m / 2; n; n /= 2) {
                Frame frame;
                using Cubic = array<F, 4>;
                vector<Cubic> parts(ceildiv(n, 128) * 4);
                auto p = alloc<Cubic>(parts.size());
                launch("fraction_cubic", {ceildiv(n, 128)}, 128, upload(v.data(), 4 * n),
                       upload(eq.data(), 2 * n), p, rho, n);
                read(parts.data(), p, parts.size());
                Cubic a{};
                for (auto &part : parts)
                    for (int k = 0; k < 4; k++)
                        a[k] = a[k] + part[k];
                require(a[0] + a[0] + a[1] + a[2] + a[3] == target, "GKR endpoints");
                tr.put(a);
                F r = SampleFp3(tr).field(), z = point[next.size()];
                next.push_back(r);
                target = a[0] + r * (a[1] + r * (a[2] + r * a[3]));
                equality = equality * (F::one() - z - r + (z * r).times(2));
                fraction_fold(v, n, r);
                for (int i = 0; i < n; i++)
                    eq[i] = eq[2 * i] + r * (eq[2 * i + 1] - eq[2 * i]);
            }
            Pair p = gate_pair(v[0], v[1]);
            require(target == equality * (p.x + rho * p.y), "GKR terminal");
            tr.put(v[0]);
            tr.put(v[1]);
            auto r = SampleFp3(tr).field();
            claim = v[0] + (v[1] - v[0]) * r;
            next.insert(next.begin(), r);
            point = std::move(next);
        }
        return {point, claim};
    }
    void open_row(Hash &tr, int index, span<const F> point, int start, span<const F> coeff, F expected) {
        auto cols = build_eq_fp3(point.first(8)), blocks = build_eq_fp3(point.subspan(8));
        auto e = weights.data() + index * (rows / 32), y = eval.data() + index * K;
        for (size_t i = 0; i < blocks.size(); i++)
            for (size_t k = 0; k < coeff.size(); k++)
                e[start + coeff.size() * i + k] = blocks[i] * coeff[k];
        evaluate(index);
        F value{};
        for (int i = 0; i < K; i++)
            value = value + cols[i] * y[i];
        require(value == expected, "GKR row evaluation");
        bind_blob(tr, y, K * sizeof(F));
    }
    void lookups(Hash &tr) {
        int m = std::bit_ceil(unsigned(l.ports_n));
        tr.put(size_t(l.ports_n));
        SampleFp3 coins(tr);
        F beta = coins.field();
        array<F, 10> a;
        for (auto &v : a)
            v = coins.field();
        vector<Pair> tree(2 * m);
        par_for(m, [&](int i) {
            auto p = w.p + (i / 2 % K) * (rows / 32) + l.ports / 32 + 20 * (i / 512) + 10 * (i % 2);
            Pair t{F{}, F::one()};
            if (i < l.ports_n) {
                t = {F::from(i % 2 ? -1 : 1), beta};
                for (int k = 0; k < 10; k++)
                    t.y = t.y + a[k].times(p[k]);
            }
            tree[m + i] = t;
        });
        auto [point, q] = gkr(tr, tree, m);
        auto eq = build_eq_fp3(point);
        F num{}, bias{};
        for (int i = 0; i < m; i++) {
            if (i < l.ports_n)
                num = num + eq[i].times(i % 2 ? -1 : 1);
            bias = bias + (i < l.ports_n ? eq[i] * beta : eq[i]);
        }
        require(q.x == num, "account numerator");
        std::rotate(point.begin(), point.begin() + 1, point.begin() + 9);
        open_row(tr, 1, point, l.ports / 32, a, q.y - bias);
        tr.put(u32(H));
        SampleFp3 sample(tr);
        beta = sample.field();
        F key = sample.field(), value = sample.field();
        tree.resize(4 * H);
        par_for(H, [&](int i) {
            auto p = w.p + (i % K) * (rows / 32) + l.bytes / 32 + 3 * (i / K);
            auto den = beta + key.times(i) + value.times(byte_pair(i));
            tree[2 * H + 2 * i] = {F::from(i64(p[0]) + p[1]), den};
            tree[2 * H + 2 * i + 1] = {F::from(-i64(p[2])), den};
        });
        auto [pt, frac] = gkr(tr, tree, 2 * H);
        auto tail = span(pt).subspan(1);
        eq = build_eq_fp3(tail);
        DotFp3 ix, table;
        for (int i = 0; i < H; i++) {
            ix.add(eq[i], i);
            table.add(eq[i], byte_pair(i));
        }
        require(frac.y == beta + key * ix.sum() + value * table.sum(), "byte denominator");
        auto left = F::one() - pt[0];
        open_row(tr, 2, tail, l.bytes / 32, array<F, 3>{left, left, F{} - pt[0]}, frac.x);
    }
    void check_w() {
        Frame frame;
        auto e = upload(weights.data(), weights.size()), p = alloc<F>(64 * T * 3);
        launch("folded_eval", {T, 16}, 128, z, e, p, rows / 32);
        Weights part(64 * T * 3);
        read(part.data(), p, part.size());
        for (int t = 0; t < T; t++)
            for (int j = 0; j < 3; j++) {
                F a{}, b{};
                for (int i = 0; i < 64; i++)
                    a = a + part[(i * T + t) * 3 + j];
                for (int i = 0; i < K; i++)
                    b = b + eval[j * K + i].times(fold.alpha[i * T + t]);
                require(a == b, "folded evaluation");
            }
        vector<u32> freq;
        for (int h = 0; h < 2; h++) {
            auto data = key.freq.data() + h * 256 * 1792, blind = key.blind_freq.data() + h * 14 * 1792;
            freq.insert(freq.end(), data, data + 256 * 1792);
            freq.insert(freq.end(), blind, blind + 14 * 1792);
        }
        auto a = upload(freq.data(), freq.size()), bad = alloc<u32>(1), tmp = alloc<u32>(n * T * 277 * 256);
        check(cuMemsetD32(bad, 0, 1));
        for (int h = 0; h < 2; h++) {
            launch("folded_ntt", {n * T * 277}, 256, z, masks, alpha, tw, tmp, n, h);
            launch("check_image", {n * T * 7}, 256, tmp, a, images, alpha, bad, n, h);
        }
        require(!scalar<u32>(bad), "B4 fold");
    }
    Digest run() {
        Frame frame;
        std::fill(weights.begin(), weights.end(), F{});
        Hash tr("solcap/private-leaf/v3");
        auto cone = [&](const char *name) {
            tr.put(ConeDesc::load(string("cones/") + name + ".cone").cone_sha256);
        };
        tr.put(claim.binding);
        cone("votor_threshold");
        tr.put(rows);
        tr.put(products);
        tr.put(size_t(l.fees));
        tr.put(size_t(l.points));
        cone("bls384_canon");
        cone("fee_rollback");
        cone("ed25519_canon255");
        tr.put(quorum);
        cone("votor_quorum");
        bits = upload(w.p, w.n);
        lap("upload");
        commit_b4();
        lap("B4");
        bind_blob(tr, c.data(), c.size() * 4);
        tr.put(tr.digest());
        check_products(tr);
        lap("Mul384");
        lookups(tr);
        lap("GKR");
        bin.expand(tr);
        auto y = alloc<int>(K * n * 256);
        launch("tensorBin", {K * n / 128, 4}, 128, bits, upload(bin.raw.p, bin.raw.n), y);
        vector<i32> j(K * n * 256);
        read(j.data(), y, j.size());
        compute_gram(v, rows, K, g, false);
        lap("Bin1 Gram");
        tr.put(u8(1));
        SampleFp3 coins(tr);
        for (int i = 0; i < rows / 32; i++)
            weights[i] = coins.field();
        evaluate(0);
        int dim = lg(rows);
        LibraMaskFp3 mask(dim, os_urandom_32());
        bind_blob(tr, j.data(), j.size() * 4);
        bind_blob(tr, g.p, g.byte_size());
        bind_blob(tr, eval.data(), K * sizeof(F));
        bind_blob(tr, mask.coeffs.data(), mask.coeffs.size() * sizeof(mask.coeffs[0]));
        tr.put(tr.digest());
        fold.sample(tr);
        array<u32, 64 * 24> packed{};
        for (int i = 0; i < K; i++)
            for (int t = 0; t < T; t++)
                packed[i / 4 * 24 + t] |= u32(u8(fold.alpha[i * T + t])) << (8 * (i % 4));
        alpha = upload(fold.alpha.p, fold.alpha.n);
        z = alloc<i32>(folded.size());
        auto a = upload(packed.data(), packed.size());
        auto do_fold = [&](Ptr src, Hash &h) {
            launch("foldBits", {rows / 1024}, 256, src, a, z, rows / 32);
            Frame temp;
            auto dst = alloc<i32>(folded.size());
            launch("interleave_folds", {rows / 256}, 256, z, dst, rows);
            read(folded.data(), dst, folded.size());
            bind_blob(h, folded.data(), folded.size() * 4);
        };
        lap("eval");
        do_fold(bits, tr);
        lap("fold W");
        check_w();
        lap("check W");
        do_fold(upload(v.p, v.n), tr);
        lap("fold V");
        SampleFp3 draws(tr);
        F m[2 * T + 1];
        for (auto &x : m)
            x = draws.field();
        Mix mix = make_mix(m);
        ConeDesc d;
        d.n = rows;
        Shape shape(d, K, K);
        F target = mix.target(shape, mix.columns(shape, fold.alpha.p), g.p) + mask.hypercube_sum();
        tr.put(target);
        int count = 1 << dim;
        auto pairs = alloc<Pair>(count), partials = alloc<Round>(count / 1024);
        launch("mixLeaf", {count / 128}, 128, z, upload(m, 2 * T + 1), pairs, rows, rows);
        launch("leaf_reduce", {count / 1024}, 128, pairs, partials, Cfg{u32(count / 2)});
        Weights point;
        auto send = [&](Round raw) {
            auto msg = add(raw, mask.round_poly(point.size(), point));
            require(msg.at0 + msg.at1 == target, "private sumcheck");
            tr.put(msg);
            auto r = SampleFp3(tr).field();
            point.push_back(r);
            target = msg.eval(r);
            return r;
        };
        Pair last = finish_rounds(pairs, count, aggregate(partials, count / 1024), send);
        require(last.prod() + mask.eval_at_point(point) == target, "private terminal");
        tr.put(last);
        return tr.digest();
    }
    static Mix make_mix(const F *m) {
        ConeDesc d;
        d.n = 65536;
        Transcript tr;
        Mix mix(Shape(d, 256, 256), tr, Method::Fast);
        for (int j = 0; j < T; j++)
            mix.lambda.push_back({m[j], m[j + T]});
        mix.gamma = m[2 * T];
        return mix;
    }
    void bridge(const Digest &leaf, SharedBuf<u32> &W, SharedBuf<u32> &V) {
        auto signs = slot::bridge::signs(leaf, n);
        par_for(K, [&](int i) {
            auto from = w.p + i * (rows / 32);
            auto to = W.p + i * (W.n / K) + rows / 32;
            SPLIFF_CHECK(
                lift.column(key, signs, from, noise.data() + i * n * 5376, c.data() + i * n * 3584, to));
            std::copy_n(to, slot::bridge::extra / 32, V.p + i * (V.n / K) + rows / 32);
        });
    }
};
