#pragma once
#include "native.hpp"
#include "memory_rows.hpp"

namespace slot::memory {
// A barrier starts a new memory epoch. Split accesses only at aligned
// word boundaries. Each entry in the chronological table owns one tick.
struct Access {
    u64 key, value;
    u32 tick;
    u8 mask;
    bool read;
    bool operator<(const Access &x) const { return key < x.key || (key == x.key && tick < x.tick); }
};
inline vector<Access> trace(const auto &job) {
    vector<Access> rows;
    u64 epoch = 0;
    size_t total = 0;
    for (size_t t = 0; t < job.traces_n; ++t)
        total += job.traces[t].accesses.size;
    rows.reserve(total + total / 8);
    for (size_t t = 0; t < job.traces_n; ++t) {
        auto view = job.traces[t].accesses;
        auto p = static_cast<const u64 *>(view.buffer().contents);
        ++epoch;
        for (size_t j = 0; j < view.size; ++j, p += 2) {
            if (!p[0]) {
                ++epoch;
                continue;
            }
            u32 op = p[0] >> 56;
            u64 addr = p[0] & ((1ULL << 40) - 1);
            constexpr int lengths[] = {4, 2, 1, 8};
            int size = lengths[(op >> 3) & 3];
            for (int i = 0; i < size;) {
                int first = (addr + i) & 7, count = std::min(8 - first, size - i);
                u8 mask = ((1 << count) - 1) << first;
                rows.push_back({(epoch << 32) + ((addr + i) >> 3), (p[1] >> (8 * i)) << (8 * first),
                                u32(rows.size() + 1), mask, (op & 7) == 1});
                i += count;
            }
        }
    }
    require(epoch < (1 << 20), "memory epoch capacity");
    std::sort(rows.begin(), rows.end());
    return rows;
}

inline u64 expand(u8 mask) {
    u64 result = 0;
    for (int i = 0; i < 8; ++i)
        if (mask >> i & 1)
            result |= 255ULL << (8 * i);
    return result;
}

inline void pack(const Shape &s, const auto &job, u64 *w, u64 *v, int pitch, std::string_view fault) {
    auto rows = trace(job);
    require(int(rows.size()) == s.events, "memory event count");
    // A partial final stripe finishes with no-op accesses to a reserved
    // word in epoch zero. Captured events always have a positive epoch.
    for (int i = s.events; i < s.active * 256; ++i)
        rows.push_back({1, 0, u32(i + 1), 0, true});
    std::rotate(rows.begin(), rows.begin() + s.events, rows.end());
    array<int, 256> used{};
    array<u64, 256> last{};
    auto pos = [&](int col, int group) { return col * pitch + s.offset / 64 + group * (width / 64); };
    auto boundary = [&](u64 key, u64 initial, u64 final, u32 tick) {
        int col = (key + (key >> 32)) & 255;
        int i = s.active + used[col]++;
        require(i < s.groups && key > last[col] && key <= key_mask, "memory boundary capacity");
        int at = pos(col, i);
        u64 delta = key - last[col] - 1;
        u64 overflow = ((key & 255) + ((key >> 32) & 255)) >> 8;
        w[at] = key | (overflow << 52);
        w[at + 1] = final;
        w[at + 2] = initial;
        w[at + 3] = tick | (delta << 24);
        w[at + 4] = delta >> 40;
        std::copy_n(w + at, 6, v + at);
        last[col] = key;
    };
    bool changed = false;
    for (size_t start = 0; start < rows.size();) {
        size_t end = start;
        u64 key = rows[start].key, seen = 0, initial = 0;
        // Recover the VM-supplied first reads. Store-first bytes need
        // no preimage and start at zero.
        while (end < rows.size() && rows[end].key == key) {
            auto &a = rows[end++];
            auto bits = expand(a.mask);
            if (a.read)
                initial |= a.value & bits & ~seen;
            seen |= bits;
        }
        u32 prev = 0;
        u64 value = initial;
        for (size_t i = start; i < end; ++i) {
            auto &a = rows[i];
            int j = a.tick - 1, at = pos(j % 256, j / 256);
            u64 bits = expand(a.mask);
            u64 next = (value & ~bits) | (a.value & bits);
            if (!changed && fault == "memory_opening" && prev && a.read && bits) {
                next ^= bits & -bits;
                changed = true;
            }
            u8 enable = a.read ? 0 : a.mask;
            w[at] = key | (u64(enable) << 56);
            w[at + 1] = value;
            w[at + 2] = next;
            w[at + 3] = prev | (u64(j - prev) << 24);
            w[at + 4] = value & next;
            std::copy_n(w + at, 4, v + at);
            auto region = (key >> 29) & 7;
            bool allowed = region >= 2;
            v[at + 3] |= (u64(enable ^ (allowed ? 255 : 0)) << 48) | (u64(allowed) << 56) |
                         (u64((region & 1) ^ (region >> 2)) << 57);
            v[at + 4] = value ^ next;
            v[at + 5] = expand(enable) ^ (value ^ next);
            value = next;
            prev = a.tick;
        }
        boundary(key, initial, value, prev);
        start = end;
    }
    for (int col = 0; col < 256; ++col) {
        // Padding is a closed, unused chain with a distinct larger key.
        u64 base = 1ULL << 51;
        require(last[col] < base, "memory padding range");
        while (used[col] < s.groups - s.active) {
            boundary(base + col, 0, 0, 0);
            base += 256;
        }
    }
    require(fault != "memory_opening" || changed, "no live memory control");
    if (fault == "memory_link")
        w[pos(0, s.active) + 1] ^= 1;
}
} // namespace slot::memory
