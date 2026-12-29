#pragma once
// Coordinates are addresses in W, not values supplied by the prover.
using Ref = vector<int>;
struct Ports {
    static constexpr int pairs = 7;
    // Each compressed tuple contains tag, key, value, timestamp.
    using Tuple = array<Ref, 4>;
    array<Tuple, 2 * pairs> cells;
    // Optional eighth pair. The second tuple uses specialist-local wire indices.
    Tuple request, response;
    int active = -1;
    static Tuple arithmetic(Circuit &c, Bit live, Word op, Word x, Word y, Word z) {
        // Tags 0..3 belong to memory. Padding encodes (4,0,0,0), including
        // lanes beyond the last specialist tile. MUL(0,0) has a distinct tag.
        Word tag = Circuit::constant(4);
        tag[3] = live;
        for (int j = 0; j < INVALID - MUL; ++j)
            tag[4 + j] = c.land(live, op[j]);
        return {refs(c, tag, 4 + INVALID - MUL), refs(c, x), refs(c, y), refs(c, z)};
    }
    struct Pin {
        int slot;
        Ref bits;
    };
    vector<Pin> known;
    vector<std::pair<Ref, Ref>> links;
    static Ref refs(Circuit &c, const Word &w, int n = 64) {
        Ref r;
        for (int j = 0; j < n; ++j)
            r.push_back(c.expose(w[j]));
        return r;
    }
    void fixed(Circuit &c, int slot, Word x, int n = 64) { known.push_back({slot, refs(c, x, n)}); }
    void fixed(Circuit &c, int slot, Bit x) { known.push_back({slot, {c.expose(x)}}); }
    void link(Circuit &c, Word x, Word y, int n = 64) { links.emplace_back(refs(c, x, n), refs(c, y, n)); }
    void event(Circuit &c, int i, Word tag, Word addr, Word pre, Word post, Word from, Word to) {
        auto cell = [&](Word value, Word time) -> Tuple {
            return {refs(c, tag, 2), refs(c, addr), refs(c, value), refs(c, time, 32)};
        };
        // Init and newly produced versions balance consumed versions and Final.
        cells[2 * i] = cell(post, to);
        cells[2 * i + 1] = cell(pre, from);
    }
    void boundary(Circuit &c, const Image &im) {
        auto bind = [&](int slot, int n = 64) {
            auto x = c.input(slot, n);
            fixed(c, slot, x, n);
            return x;
        };
        Word tag = bind(BTAG, 2), addr = bind(BADDR), initial = bind(BVAL);
        Word value = c.input(BFINAL), time = c.input(BTS, 32), output = bind(FIXED_OUT);
        Bit io = bind(OUTPUT, 1)[0], extra = c.input(EXTRA, 1)[0];
        c.same(c.mask(io, value), output);
        // Extra RAM cells have a strictly increasing (address/8 + 1) index.
        // Empty rows retain that index and contribute the same neutral pair.
        Word prev = c.input(PREV, 62), next = c.input(EXADDR, 62), gap = c.input(DELTA, 62);
        c.monotone(prev, next, c.inv(extra), gap, 62);
        link(c, prev, next, 62);
        Word ix = c.adder(next, Circuit::constant(~0ull));
        c.eq(c.land(extra, ix[61]), 0);
        Word key{};
        for (int j = 3; j < 64; ++j)
            key[j] = ix[j - 3];
        auto outside = [&](u64 lo, u64 hi) {
            c.eq(c.land(extra, c.land(c.inv(c.below(key, lo)), c.below(key, hi))), 0);
        };
        outside(im.origin, im.origin + 8 * ((im.code.size() + 1) / 2));
        outside(0x300000, 0x300020);
        // Parallel fixed and sparse boundary ports avoid an extra
        // padded witness block whenever count is an exact tile multiple.
        auto neutral = [&](Bit idle, const Word &v, const Word &t) {
            for (Bit bit : v)
                c.v(c.add(idle, bit));
            for (Bit bit : t)
                c.v(c.add(idle, bit));
        };
        neutral(c.zero(tag), value, time);
        event(c, 5, tag, addr, value, initial, time, {});
        Word lastValue = c.input(EXVAL), lastTime = c.input(EXTS, 32);
        neutral(c.inv(extra), lastValue, lastTime);
        // For an idle pair the two versions are identical, regardless of key.
        event(c, 6, Circuit::constant(3), key, lastValue, {}, lastTime, {});
    }
};
