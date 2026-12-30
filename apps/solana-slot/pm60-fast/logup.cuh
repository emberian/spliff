#pragma once
#include "field.cuh"

// A transaction start or syscall barrier opens a fresh address space.
// One worker owns each nonempty interval. Hash tables are disjoint ranges
// indexed by the starting barrier, with room for two words per access.
struct Event {
    W epoch, word, prev, tick;
    U before, after;
    W mask, last;
};
static_assert(sizeof(Event) == 40);
FN int access_width(W tag) { return (0x8124u >> (4 * ((tag >> 11) & 3))) & 15; }

ENTRY intervals(const uint4 *access, int count, W *map, Event *events, W *used, W *bad) {
    int start = IDX;
    if (start >= count - 1 || access[start].y || !access[start + 1].y)
        return;
    int end = start + 1, size = 0;
    while (end < count && access[end].y) {
        auto a = access[end++];
        size += 1 + ((a.x & 7) + access_width(a.y) > 8);
    }
    W space = 4 * (end - start - 1);
    W *table = map + 4 * start;
    W out = atomicAdd(used, size);
    if (out + size > 10000000u) {
        atomicOr(bad, 4096u);
        return;
    }
    for (int i = start + 1; i < end; i++) {
        auto a = access[i];
        U data = U(a.z) | (U(a.w) << 32);
        int width = access_width(a.y);
        W base = ((a.y & 255) << 29) + (a.x >> 3);
        for (int j = 0; j < width;) {
            int shift = (a.x + j) & 7;
            int len = min(8 - shift, width - j);
            W word = base + W(j != 0), slot = __umulhi(word * 0x9e3779b9u, space);
            while (table[slot] && events[table[slot] - 1].word != word)
                if (++slot == space)
                    slot = 0;
            W old = table[slot];
            Event e{};
            e.epoch = start + 1;
            e.word = word;
            e.tick = 2 * i + 1 + (j != 0);
            e.last = 1;
            W known = 0;
            if (old) {
                Event &prev = events[old - 1];
                prev.last = 0;
                e.before = prev.after;
                e.prev = prev.tick;
                known = (prev.mask >> 8) & 255;
            }
            W bytes = ((1u << len) - 1) << shift;
            bool reading = ((a.y >> 8) & 7) == 1;
            U bits = (~0ull >> (64 - 8 * len)) << (8 * shift);
            U next = (data >> (8 * j)) << (8 * shift);
            e.after = (e.before & ~bits) | (next & bits);
            if (reading) {
                W check = known & bytes;
                for (int k = 0; k < 8; k++)
                    if ((check >> k & 1) && Byte(e.before >> (8 * k)) != Byte(e.after >> (8 * k)))
                        atomicOr(bad, 8192u);
            }
            e.mask = known | ((known | bytes) << 8) | (bytes << 16) | (W(reading) << 24);
            events[out] = e;
            table[slot] = ++out;
            j += len;
        }
    }
}

// Denominators and numerators stay in P60 throughout. Pad leaves are 0/1.
// For the last event we include the return from (tick, value, known) to
// the empty state (0,0,0). The intermediate final-state fractions cancel.
struct Fraction {
    U num, den;
};
FN Fraction join(Fraction a, Fraction b) {
    return {plusp(mul(a.num, b.den), mul(b.num, a.den)), mul(a.den, b.den)};
}
FN Fraction difference(U a, U b) { return {minus_p(b, a), mul(a, b)}; }
FN U state(U h, W tick, U data, W known, const U *c) {
    h = plusp(h, mul(c[3], tick));
    h = plusp(h, mul(c[4], W(data)));
    h = plusp(h, mul(c[5], W(data >> 32)));
    return plusp(h, mul(c[6], known));
}
FN void reduce_block(Fraction x, Fraction *out) {
    __shared__ Fraction a[256];
    int t = threadIdx.x;
    a[t] = x;
    __syncthreads();
    for (int i = 128; i; i >>= 1) {
        if (t < i)
            a[t] = join(a[t], a[t + i]);
        __syncthreads();
    }
    if (!t)
        out[blockIdx.x] = a[0];
}
ENTRY fractions(const Event *events, int count, const W *port, int accounts, const W *table, const U *c,
                Fraction *out) {
    int i = IDX;
    Fraction f = {0, 1};
    if (i < count) {
        Event e = events[i];
        U h = plusp(c[0], plusp(mul(c[1], e.epoch), mul(c[2], e.word)));
        U prev = state(h, e.prev, e.before, e.mask & 255, c);
        U after = e.last ? h : state(h, e.tick, e.after, (e.mask >> 8) & 255, c);
        f = difference(prev, after);
    } else if (i < count + accounts) {
        auto q = port + (i - count) * 20;
        U a = c[7], b = c[7];
        for (int j = 0; j < 10; j++) {
            a = plusp(a, mul(c[8 + j], q[j]));
            b = plusp(b, mul(c[8 + j], q[j + 10]));
        }
        f = difference(a, b);
    } else if (i < count + accounts + 65536) {
        W k = i - count - accounts;
        auto q = table + 3 * k;
        f = {minus_p(plusp(q[0], q[1]), q[2]), plusp(c[18], k)};
    }
    reduce_block(f, out);
}
ENTRY reduce_fractions(const Fraction *in, int n, Fraction *out) {
    Fraction x = IDX < n ? in[IDX] : Fraction{0, 1};
    reduce_block(x, out);
}
ENTRY eventtrace(const Event *events, W *w, W *v, int base, int n, W *bad) {
    int i = IDX;
    if (i >= n)
        return;
    auto p = tile(w, v, 10, i);
    Event e = events[i + base];
    if (e.tick <= e.prev || e.last > 1 || !e.epoch)
        atomicOr(bad, 16384u);
    p.input(e.epoch);
    p.input(e.word);
    p.input(e.prev);
    p.input(e.tick - e.prev - 1);
    p.input(W(e.before));
    p.input(W(e.before >> 32));
    p.input(W(e.after));
    p.input(W(e.after >> 32));
    p.input(e.mask);
    p.input(e.last);
}
